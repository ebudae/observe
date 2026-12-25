#include "observe/core/bitmap_mask.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

namespace observe::core {

std::string format_layer_bits_es(LayerBits bits) {
    std::string out;
    auto append = [&](std::string_view tag) {
        if (!out.empty()) out += " | ";
        out.append(tag);
    };

    for (std::size_t i = 0; i < kSemanticClassCount; ++i) {
        const auto cls = static_cast<SemanticClass>(i);
        if ((bits & semantic_class_bit(cls)) != 0) {
            append(display_name_es(cls));
        }
    }
    if ((bits & kBitManual) != 0) append("Manual");
    if ((bits & kBitAiPredicted) != 0) append("IA");
    if ((bits & kBitForceExcludeSfM) != 0) append("-SfM");
    if ((bits & kBitForceExcludeMVS) != 0) append("-MVS");
    if ((bits & kBitForceExcludeTexture) != 0) append("-Tex");
    if ((bits & kBitAnchorHighWeight) != 0) append("+Ancla");
    if (out.empty()) return "Sin asignar";
    return out;
}

SemanticBitmapMask::SemanticBitmapMask(int width, int height) {
    reset(width, height);
}

void SemanticBitmapMask::reset(int width, int height) {
    width_ = std::max(0, width);
    height_ = std::max(0, height);
    const std::size_t count = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    class_map_.assign(count, kUnassignedLabel);
    instance_map_.assign(count, 0);
    layer_bits_.assign(count, 0);
    instance_bits_.assign(count, 0);
    instance_palette_.assign(1, "");
    undo_stack_.clear();
    redo_stack_.clear();
    ++revision_;
}

bool SemanticBitmapMask::has_extended_bit_tensor_data() const noexcept {
    const std::size_t n = layer_bits_.size();
    for (std::size_t i = 0; i < n; ++i) {
        const LayerBits b = layer_bits_[i];
        const LayerBits sem = b & kAllSemanticClassBitMask;
        // Multi-bit semantic combination, provenance bits, overrides, or custom planes
        if ((sem & (sem - 1)) != 0) return true;
        if ((b & ~kAllSemanticClassBitMask) != 0) return true;
        const std::uint64_t ib = instance_bits_[i];
        if ((ib & (ib - 1)) != 0) return true; // Multiple simultaneous instances on same pixel
    }
    return false;
}

void SemanticBitmapMask::sync_legacy_pixel(std::size_t idx) noexcept {
    const LayerBits bits = layer_bits_[idx];
    class_map_[idx] = primary_label_from_bits(bits);
    if ((bits & kAllSemanticClassBitMask) == 0) {
        instance_map_[idx] = 0;
        instance_bits_[idx] = 0;
        return;
    }
    // Keep primary instance_map_[idx] valid against instance_bits_ if palette index <= 64
    if (instance_map_[idx] > 0 && instance_map_[idx] <= 64u) {
        const std::uint64_t bit = std::uint64_t{1} << (instance_map_[idx] - 1u);
        if ((instance_bits_[idx] & bit) == 0) {
            instance_map_[idx] = 0;
        }
    }
    if (instance_map_[idx] == 0 && instance_bits_[idx] != 0) {
        std::uint64_t ib = instance_bits_[idx];
        std::uint16_t slot = 1;
        while ((ib & 1ULL) == 0 && slot < 64u) {
            ib >>= 1;
            ++slot;
        }
        if (slot < instance_palette_.size()) {
            instance_map_[idx] = slot;
        }
    }
}

bool SemanticBitmapMask::load_class_buffer(int width, int height, const std::uint8_t* data) {
    if (width <= 0 || height <= 0 || !data) {
        return false;
    }
    reset(width, height);
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t lbl = (data[i] <= static_cast<std::uint8_t>(kSemanticClassCount)) ? data[i] : kUnassignedLabel;
        class_map_[i] = lbl;
        layer_bits_[i] = layer_bit_from_label(lbl);
    }
    ++revision_;
    return true;
}

bool SemanticBitmapMask::load_instance_buffer(int width,
                                              int height,
                                              const std::uint16_t* indices,
                                              const std::vector<std::string>& palette) {
    if (width != width_ || height != height_ || !indices || empty()) {
        return false;
    }
    instance_palette_.clear();
    if (palette.empty() || !palette[0].empty()) {
        instance_palette_.push_back("");
    }
    for (const auto& s : palette) {
        if (instance_palette_.size() == 1 && s.empty()) continue;
        instance_palette_.push_back(s);
    }
    const std::size_t count = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    const std::uint16_t max_idx = static_cast<std::uint16_t>(instance_palette_.size() - 1);
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint16_t iv = (indices[i] <= max_idx && (layer_bits_[i] & kAllSemanticClassBitMask) != 0)
            ? indices[i]
            : 0;
        instance_map_[i] = iv;
        instance_bits_[i] = (iv >= 1u && iv <= 64u) ? (std::uint64_t{1} << (iv - 1u)) : 0ULL;
    }
    ++revision_;
    return true;
}

bool SemanticBitmapMask::load_bit_tensor(int width,
                                         int height,
                                         const LayerBits* layer_bits_data,
                                         const std::uint64_t* instance_bits_data,
                                         const std::vector<std::string>& palette) {
    if (width <= 0 || height <= 0 || !layer_bits_data) {
        return false;
    }
    reset(width, height);
    if (!palette.empty()) {
        instance_palette_.clear();
        if (!palette[0].empty()) instance_palette_.push_back("");
        for (const auto& s : palette) {
            if (instance_palette_.size() == 1 && s.empty()) continue;
            instance_palette_.push_back(s);
        }
    }
    const std::size_t count = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    const std::size_t max_inst_bits = (instance_palette_.size() > 1)
        ? std::min<std::size_t>(64u, instance_palette_.size() - 1u)
        : 0u;
    const std::uint64_t valid_inst_mask = (max_inst_bits >= 64u)
        ? ~std::uint64_t{0}
        : ((max_inst_bits > 0u) ? ((std::uint64_t{1} << max_inst_bits) - 1u) : 0ULL);

    for (std::size_t i = 0; i < count; ++i) {
        layer_bits_[i] = layer_bits_data[i];
        instance_bits_[i] = instance_bits_data ? (instance_bits_data[i] & valid_inst_mask) : 0ULL;
        instance_map_[i] = 0;
        sync_legacy_pixel(i);
    }
    ++revision_;
    return true;
}

std::uint16_t SemanticBitmapMask::intern_instance_id(std::string_view instance_id) {
    if (instance_id.empty()) {
        return 0;
    }
    for (std::size_t i = 1; i < instance_palette_.size(); ++i) {
        if (instance_palette_[i] == instance_id) {
            return static_cast<std::uint16_t>(i);
        }
    }
    if (instance_palette_.size() >= 65535u) {
        return 0;
    }
    instance_palette_.emplace_back(instance_id);
    return static_cast<std::uint16_t>(instance_palette_.size() - 1);
}

std::uint16_t SemanticBitmapMask::find_instance_index(std::string_view instance_id) const noexcept {
    if (instance_id.empty()) return 0;
    for (std::size_t i = 1; i < instance_palette_.size(); ++i) {
        if (instance_palette_[i] == instance_id) {
            return static_cast<std::uint16_t>(i);
        }
    }
    return 0;
}

std::string_view SemanticBitmapMask::instance_id_for_index(std::uint16_t idx) const noexcept {
    if (idx < instance_palette_.size()) {
        return instance_palette_[idx];
    }
    return {};
}

std::uint8_t SemanticBitmapMask::label_at(int x, int y) const noexcept {
    if (x < 0 || y < 0 || x >= width_ || y >= height_) {
        return kUnassignedLabel;
    }
    return class_map_[static_cast<std::size_t>(y) * width_ + static_cast<std::size_t>(x)];
}

std::uint16_t SemanticBitmapMask::instance_index_at(int x, int y) const noexcept {
    if (x < 0 || y < 0 || x >= width_ || y >= height_) {
        return 0;
    }
    return instance_map_[static_cast<std::size_t>(y) * width_ + static_cast<std::size_t>(x)];
}

LayerBits SemanticBitmapMask::layer_bits_at(int x, int y) const noexcept {
    if (x < 0 || y < 0 || x >= width_ || y >= height_) {
        return 0;
    }
    return layer_bits_[static_cast<std::size_t>(y) * width_ + static_cast<std::size_t>(x)];
}

LayerBits SemanticBitmapMask::layer_bits_at_uv(float u, float v) const noexcept {
    if (empty()) return 0;
    const int x = std::clamp(static_cast<int>(std::floor(u * static_cast<float>(width_))), 0, width_ - 1);
    const int y = std::clamp(static_cast<int>(std::floor(v * static_cast<float>(height_))), 0, height_ - 1);
    return layer_bits_at(x, y);
}

std::uint64_t SemanticBitmapMask::instance_bits_at(int x, int y) const noexcept {
    if (x < 0 || y < 0 || x >= width_ || y >= height_) {
        return 0;
    }
    return instance_bits_[static_cast<std::size_t>(y) * width_ + static_cast<std::size_t>(x)];
}

std::uint64_t SemanticBitmapMask::instance_bits_at_uv(float u, float v) const noexcept {
    if (empty()) return 0;
    const int x = std::clamp(static_cast<int>(std::floor(u * static_cast<float>(width_))), 0, width_ - 1);
    const int y = std::clamp(static_cast<int>(std::floor(v * static_cast<float>(height_))), 0, height_ - 1);
    return instance_bits_at(x, y);
}

bool SemanticBitmapMask::has_instance_at(int x, int y, std::string_view instance_id) const noexcept {
    if (empty() || instance_id.empty()) return false;
    const std::uint16_t idx = find_instance_index(instance_id);
    if (idx == 0) return false;
    if (idx <= 64u) {
        if ((instance_bits_at(x, y) & (std::uint64_t{1} << (idx - 1u))) != 0) {
            return true;
        }
    }
    return instance_index_at(x, y) == idx;
}

bool SemanticBitmapMask::has_instance_at_uv(float u, float v, std::string_view instance_id) const noexcept {
    if (empty() || instance_id.empty()) return false;
    const int x = std::clamp(static_cast<int>(std::floor(u * static_cast<float>(width_))), 0, width_ - 1);
    const int y = std::clamp(static_cast<int>(std::floor(v * static_cast<float>(height_))), 0, height_ - 1);
    return has_instance_at(x, y, instance_id);
}

std::vector<std::string> SemanticBitmapMask::instance_ids_at(int x, int y) const {
    std::vector<std::string> out;
    if (x < 0 || y < 0 || x >= width_ || y >= height_) return out;
    const std::uint64_t ib = instance_bits_at(x, y);
    const std::size_t lim = std::min<std::size_t>(64u, instance_palette_.size() > 0 ? instance_palette_.size() - 1u : 0u);
    for (std::size_t b = 0; b < lim; ++b) {
        if ((ib & (std::uint64_t{1} << b)) != 0 && !instance_palette_[b + 1u].empty()) {
            out.push_back(instance_palette_[b + 1u]);
        }
    }
    const std::uint16_t prim = instance_index_at(x, y);
    if (prim > 64u && prim < instance_palette_.size() && !instance_palette_[prim].empty()) {
        out.push_back(instance_palette_[prim]);
    }
    return out;
}

std::optional<SemanticClass> SemanticBitmapMask::class_at_uv(float u, float v) const noexcept {
    if (empty()) return std::nullopt;
    const int x = std::clamp(static_cast<int>(std::floor(u * static_cast<float>(width_))), 0, width_ - 1);
    const int y = std::clamp(static_cast<int>(std::floor(v * static_cast<float>(height_))), 0, height_ - 1);
    return decode_semantic_label(label_at(x, y));
}

std::string_view SemanticBitmapMask::instance_id_at_uv(float u, float v) const noexcept {
    if (empty()) return {};
    const int x = std::clamp(static_cast<int>(std::floor(u * static_cast<float>(width_))), 0, width_ - 1);
    const int y = std::clamp(static_cast<int>(std::floor(v * static_cast<float>(height_))), 0, height_ - 1);
    return instance_id_for_index(instance_index_at(x, y));
}

void SemanticBitmapMask::push_undo_snapshot() {
    if (empty()) return;
    if (undo_stack_.size() >= kMaxUndoSteps) {
        undo_stack_.erase(undo_stack_.begin());
    }
    undo_stack_.push_back({class_map_, instance_map_, layer_bits_, instance_bits_});
    redo_stack_.clear();
}

bool SemanticBitmapMask::undo() {
    if (undo_stack_.empty()) return false;
    redo_stack_.push_back({std::move(class_map_), std::move(instance_map_),
                           std::move(layer_bits_), std::move(instance_bits_)});
    auto snap = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    class_map_ = std::move(snap.class_map);
    instance_map_ = std::move(snap.instance_map);
    layer_bits_ = std::move(snap.layer_bits);
    instance_bits_ = std::move(snap.instance_bits);
    ++revision_;
    return true;
}

bool SemanticBitmapMask::redo() {
    if (redo_stack_.empty()) return false;
    undo_stack_.push_back({std::move(class_map_), std::move(instance_map_),
                           std::move(layer_bits_), std::move(instance_bits_)});
    auto snap = std::move(redo_stack_.back());
    redo_stack_.pop_back();
    class_map_ = std::move(snap.class_map);
    instance_map_ = std::move(snap.instance_map);
    layer_bits_ = std::move(snap.layer_bits);
    instance_bits_ = std::move(snap.instance_bits);
    ++revision_;
    return true;
}

void SemanticBitmapMask::write_pixel_index(std::size_t idx,
                                           std::uint8_t label,
                                           std::uint16_t instance_idx,
                                           bool protect_assigned,
                                           MaskPaintMode mode,
                                           bool is_ai_provenance) noexcept {
    if (idx >= layer_bits_.size()) return;
    const std::uint16_t valid_inst = (instance_idx < instance_palette_.size()) ? instance_idx : 0;

    // Label 0 = full eraser across all semantic layers and instances
    if (label == kUnassignedLabel) {
        layer_bits_[idx] = 0;
        instance_bits_[idx] = 0;
        instance_map_[idx] = 0;
        class_map_[idx] = kUnassignedLabel;
        return;
    }

    const auto cls_opt = decode_semantic_label(label);
    if (!cls_opt.has_value()) return;
    const SemanticClass cls = *cls_opt;
    const LayerBits bit = semantic_class_bit(cls);

    if (mode == MaskPaintMode::RemoveLayerBit) {
        layer_bits_[idx] &= ~bit;
        if (valid_inst >= 1u && valid_inst <= 64u) {
            instance_bits_[idx] &= ~(std::uint64_t{1} << (valid_inst - 1u));
        }
        if (valid_inst > 0 && instance_map_[idx] == valid_inst) {
            instance_map_[idx] = 0;
        }
        if ((layer_bits_[idx] & kAllSemanticClassBitMask) == 0) {
            layer_bits_[idx] = 0;
            instance_bits_[idx] = 0;
            instance_map_[idx] = 0;
        }
        sync_legacy_pixel(idx);
        return;
    }

    const LayerBits cur = layer_bits_[idx];
    if (protect_assigned) {
        if (mode == MaskPaintMode::AutoOrthogonal && is_modifier_class(cls)) {
            if ((cur & bit) != 0) return;
        } else if ((cur & kAllSemanticClassBitMask) != 0) {
            return;
        }
    }

    LayerBits next = cur;
    if (mode == MaskPaintMode::Exclusive) {
        next = (cur & ~(kAllSemanticClassBitMask | kBitAiPredicted)) | bit;
        instance_bits_[idx] = 0;
        instance_map_[idx] = 0;
    } else if (mode == MaskPaintMode::AdditiveOr) {
        next = cur | bit;
    } else {
        // AutoOrthogonal (default):
        //   - Base class replaces Axis 1 Base bits while PRESERVING Axis 2 Modifiers (Reflective/Repetitive/Identified)
        //   - Modifier class OR-stacks on top of whatever Base class is underneath!
        if (is_modifier_class(cls)) {
            next = cur | bit;
        } else {
            next = (cur & ~kBaseClassBitMask) | bit;
        }
    }

    if (is_ai_provenance) {
        next |= kBitAiPredicted;
    } else {
        next |= kBitManual;
        if (mode == MaskPaintMode::Exclusive) {
            next &= ~kBitAiPredicted;
        }
    }

    layer_bits_[idx] = next;
    if (valid_inst > 0) {
        if (valid_inst <= 64u) {
            instance_bits_[idx] |= (std::uint64_t{1} << (valid_inst - 1u));
        }
        instance_map_[idx] = valid_inst;
    }
    sync_legacy_pixel(idx);
}

void SemanticBitmapMask::write_pixel(int x, int y,
                                     std::uint8_t label,
                                     std::uint16_t instance_idx,
                                     bool protect_assigned,
                                     MaskPaintMode mode,
                                     bool is_ai_provenance) noexcept {
    if (x < 0 || y < 0 || x >= width_ || y >= height_) return;
    const std::size_t idx = static_cast<std::size_t>(y) * width_ + static_cast<std::size_t>(x);
    write_pixel_index(idx, label, instance_idx, protect_assigned, mode, is_ai_provenance);
}

void SemanticBitmapMask::clear_all() {
    if (empty()) return;
    push_undo_snapshot();
    std::fill(class_map_.begin(), class_map_.end(), kUnassignedLabel);
    std::fill(instance_map_.begin(), instance_map_.end(), 0);
    std::fill(layer_bits_.begin(), layer_bits_.end(), 0);
    std::fill(instance_bits_.begin(), instance_bits_.end(), 0);
    ++revision_;
}

std::size_t SemanticBitmapMask::clear_ai_only() {
    if (empty()) return 0;
    std::size_t will_clear = 0;
    for (LayerBits b : layer_bits_) {
        if ((b & kBitAiPredicted) != 0 && (b & kBitManual) == 0) {
            ++will_clear;
        }
    }
    if (will_clear == 0) return 0;
    push_undo_snapshot();
    for (std::size_t i = 0; i < layer_bits_.size(); ++i) {
        if ((layer_bits_[i] & kBitAiPredicted) != 0 && (layer_bits_[i] & kBitManual) == 0) {
            layer_bits_[i] = 0;
            instance_bits_[i] = 0;
            instance_map_[i] = 0;
            class_map_[i] = kUnassignedLabel;
        } else if ((layer_bits_[i] & kBitAiPredicted) != 0) {
            // Pixel has both Manual & AI flags: strip AI provenance flag while preserving Manual bits
            layer_bits_[i] &= ~kBitAiPredicted;
        }
    }
    ++revision_;
    return will_clear;
}

std::size_t SemanticBitmapMask::clear_single_layer(SemanticClass cls) {
    if (empty()) return 0;
    const LayerBits bit = semantic_class_bit(cls);
    if (bit == 0) return 0;
    std::size_t affected = 0;
    for (LayerBits b : layer_bits_) {
        if ((b & bit) != 0) ++affected;
    }
    if (affected == 0) return 0;
    push_undo_snapshot();
    for (std::size_t i = 0; i < layer_bits_.size(); ++i) {
        if ((layer_bits_[i] & bit) == 0) continue;
        layer_bits_[i] &= ~bit;
        if ((layer_bits_[i] & kAllSemanticClassBitMask) == 0) {
            layer_bits_[i] = 0;
            instance_bits_[i] = 0;
            instance_map_[i] = 0;
        }
        sync_legacy_pixel(i);
    }
    ++revision_;
    return affected;
}

void SemanticBitmapMask::fill_all(std::uint8_t label,
                                  std::uint16_t instance_idx,
                                  bool protect_assigned,
                                  MaskPaintMode mode) {
    if (empty()) return;
    push_undo_snapshot();
    const std::size_t count = layer_bits_.size();
    for (std::size_t i = 0; i < count; ++i) {
        write_pixel_index(i, label, instance_idx, protect_assigned, mode, false);
    }
    ++revision_;
}

void SemanticBitmapMask::paint_disc(float cx, float cy, float radius_px,
                                    std::uint8_t label, std::uint16_t instance_idx,
                                    bool protect_assigned, MaskPaintMode mode) {
    if (empty()) return;
    const float r = std::max(0.5f, radius_px);
    const float r2 = r * r;
    const int x0 = std::max(0, static_cast<int>(std::floor(cx - r)));
    const int x1 = std::min(width_ - 1, static_cast<int>(std::ceil(cx + r)));
    const int y0 = std::max(0, static_cast<int>(std::floor(cy - r)));
    const int y1 = std::min(height_ - 1, static_cast<int>(std::ceil(cy + r)));

    for (int y = y0; y <= y1; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f) - cy;
        for (int x = x0; x <= x1; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f) - cx;
            if (dx * dx + dy * dy <= r2) {
                write_pixel(x, y, label, instance_idx, protect_assigned, mode, false);
            }
        }
    }
    ++revision_;
}

void SemanticBitmapMask::paint_stroke(float x0, float y0, float x1, float y1, float radius_px,
                                      std::uint8_t label, std::uint16_t instance_idx,
                                      bool protect_assigned, MaskPaintMode mode) {
    if (empty()) return;
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float dist = std::sqrt(dx * dx + dy * dy);
    const float step = std::max(1.0f, radius_px * 0.35f);
    const int steps = std::max(1, static_cast<int>(std::ceil(dist / step)));

    for (int s = 0; s <= steps; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(steps);
        paint_disc(x0 + dx * t, y0 + dy * t, radius_px, label, instance_idx, protect_assigned, mode);
    }
}

void SemanticBitmapMask::paint_rect(int x0, int y0, int x1, int y1,
                                    std::uint8_t label, std::uint16_t instance_idx,
                                    bool protect_assigned, MaskPaintMode mode) {
    if (empty()) return;
    const int min_x = std::clamp(std::min(x0, x1), 0, width_ - 1);
    const int max_x = std::clamp(std::max(x0, x1), 0, width_ - 1);
    const int min_y = std::clamp(std::min(y0, y1), 0, height_ - 1);
    const int max_y = std::clamp(std::max(y0, y1), 0, height_ - 1);

    for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
            write_pixel(x, y, label, instance_idx, protect_assigned, mode, false);
        }
    }
    ++revision_;
}

void SemanticBitmapMask::paint_polygon_uv(const std::vector<glm::vec2>& polygon_uv,
                                          std::uint8_t label,
                                          std::uint16_t instance_idx,
                                          bool protect_assigned,
                                          MaskPaintMode mode) {
    if (empty() || polygon_uv.size() < 3) return;

    std::vector<glm::vec2> pts;
    pts.reserve(polygon_uv.size());
    float min_y = static_cast<float>(height_);
    float max_y = 0.0f;
    for (const auto& uv : polygon_uv) {
        if (!std::isfinite(uv.x) || !std::isfinite(uv.y)) return;
        const float px = uv.x * static_cast<float>(width_);
        const float py = uv.y * static_cast<float>(height_);
        pts.emplace_back(px, py);
        min_y = std::min(min_y, py);
        max_y = std::max(max_y, py);
    }

    const int y_start = std::clamp(static_cast<int>(std::floor(min_y)), 0, height_ - 1);
    const int y_end = std::clamp(static_cast<int>(std::ceil(max_y)), 0, height_ - 1);

    std::vector<float> intersections;
    intersections.reserve(pts.size());

    // Exact scanline even-odd fill (supports both convex and concave polygons)
    for (int y = y_start; y <= y_end; ++y) {
        const float sy = static_cast<float>(y) + 0.5f;
        intersections.clear();

        const std::size_t n = pts.size();
        for (std::size_t i = 0; i < n; ++i) {
            const glm::vec2& a = pts[i];
            const glm::vec2& b = pts[(i + 1) % n];
            if ((a.y <= sy && b.y > sy) || (b.y <= sy && a.y > sy)) {
                const float t = (sy - a.y) / (b.y - a.y);
                intersections.push_back(a.x + t * (b.x - a.x));
            }
        }

        std::sort(intersections.begin(), intersections.end());
        for (std::size_t i = 0; i + 1 < intersections.size(); i += 2) {
            const int x_start = std::clamp(static_cast<int>(std::floor(intersections[i])), 0, width_ - 1);
            const int x_end = std::clamp(static_cast<int>(std::ceil(intersections[i + 1])) - 1, 0, width_ - 1);
            for (int x = x_start; x <= x_end; ++x) {
                write_pixel(x, y, label, instance_idx, protect_assigned, mode, false);
            }
        }
    }
    ++revision_;
}

std::size_t SemanticBitmapMask::flood_fill(int seed_x, int seed_y,
                                           std::uint8_t label, std::uint16_t instance_idx,
                                           MaskPaintMode mode) {
    if (empty() || seed_x < 0 || seed_y < 0 || seed_x >= width_ || seed_y >= height_) {
        return 0;
    }

    const std::size_t seed_idx = static_cast<std::size_t>(seed_y) * width_ + static_cast<std::size_t>(seed_x);
    const LayerBits target_sem = layer_bits_[seed_idx] & kAllSemanticClassBitMask;
    const std::uint64_t target_inst_bits = instance_bits_[seed_idx];

    // Check if applying write_pixel_index to seed would be a no-op
    const LayerBits before_b = layer_bits_[seed_idx];
    const std::uint64_t before_ib = instance_bits_[seed_idx];
    const std::uint16_t before_im = instance_map_[seed_idx];
    write_pixel_index(seed_idx, label, instance_idx, false, mode, false);
    if (layer_bits_[seed_idx] == before_b && instance_bits_[seed_idx] == before_ib && instance_map_[seed_idx] == before_im) {
        return 0;
    }

    std::vector<std::uint8_t> vis(layer_bits_.size(), 0);
    std::queue<std::pair<int, int>> q;
    q.emplace(seed_x, seed_y);
    vis[seed_idx] = 1;
    std::size_t filled = 1;

    constexpr int dx[4] = {1, -1, 0, 0};
    constexpr int dy[4] = {0, 0, 1, -1};

    while (!q.empty()) {
        const auto [cx, cy] = q.front();
        q.pop();

        for (int k = 0; k < 4; ++k) {
            const int nx = cx + dx[k];
            const int ny = cy + dy[k];
            if (nx < 0 || ny < 0 || nx >= width_ || ny >= height_) continue;
            const std::size_t nidx = static_cast<std::size_t>(ny) * width_ + static_cast<std::size_t>(nx);
            if (vis[nidx]) continue;
            if ((layer_bits_[nidx] & kAllSemanticClassBitMask) == target_sem &&
                instance_bits_[nidx] == target_inst_bits) {
                vis[nidx] = 1;
                write_pixel_index(nidx, label, instance_idx, false, mode, false);
                q.emplace(nx, ny);
                ++filled;
            }
        }
    }

    ++revision_;
    return filled;
}

void SemanticBitmapMask::rasterize_regions(const std::vector<SemanticRegion>& regions) {
    if (empty() || regions.empty()) return;

    auto layer_priority = [](SemanticClass cls) -> int {
        switch (cls) {
            case SemanticClass::Sky: return 0;
            case SemanticClass::Ground: return 1;
            case SemanticClass::Static: return 2;
            case SemanticClass::Tree: return 3;
            case SemanticClass::Intermittent: return 4;
            case SemanticClass::Dynamic: return 5;
            case SemanticClass::Person: return 6;
            case SemanticClass::Repetitive: return 7;
            case SemanticClass::Identified: return 8;
            case SemanticClass::Reflective: return 9;
            case SemanticClass::Count: break;
        }
        return 2;
    };

    std::vector<const SemanticRegion*> ordered;
    ordered.reserve(regions.size());
    for (const auto& reg : regions) ordered.push_back(&reg);
    std::stable_sort(ordered.begin(), ordered.end(), [&](const SemanticRegion* a, const SemanticRegion* b) {
        return layer_priority(a->semantic_class) < layer_priority(b->semantic_class);
    });

    for (const SemanticRegion* reg : ordered) {
        if (reg->polygon_uv.size() < 3) continue;
        const std::uint8_t lbl = encode_semantic_label(reg->semantic_class);
        const std::uint16_t inst = intern_instance_id(reg->instance_id);
        paint_polygon_uv(reg->polygon_uv, lbl, inst, false, MaskPaintMode::AutoOrthogonal);
    }
}

std::array<std::size_t, kSemanticClassCount + 1> SemanticBitmapMask::count_pixels_by_label() const noexcept {
    std::array<std::size_t, kSemanticClassCount + 1> counts{};
    for (LayerBits b : layer_bits_) {
        const LayerBits sem = b & kAllSemanticClassBitMask;
        if (sem == 0) {
            ++counts[0];
            continue;
        }
        for (std::size_t c = 0; c < kSemanticClassCount; ++c) {
            if ((sem & (LayerBits{1} << c)) != 0) {
                ++counts[c + 1];
            }
        }
    }
    return counts;
}

std::vector<std::string> SemanticBitmapMask::active_instance_ids() const {
    std::vector<bool> used(instance_palette_.size(), false);
    const std::size_t count = layer_bits_.size();
    std::uint64_t any_bits = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if ((layer_bits_[i] & kAllSemanticClassBitMask) == 0) continue;
        any_bits |= instance_bits_[i];
        const std::uint16_t idx = instance_map_[i];
        if (idx > 0 && idx < used.size()) {
            used[idx] = true;
        }
    }
    const std::size_t lim = std::min<std::size_t>(64u, used.size() > 0 ? used.size() - 1u : 0u);
    for (std::size_t b = 0; b < lim; ++b) {
        if ((any_bits & (std::uint64_t{1} << b)) != 0) {
            used[b + 1u] = true;
        }
    }
    std::vector<std::string> out;
    for (std::size_t i = 1; i < used.size(); ++i) {
        if (used[i] && !instance_palette_[i].empty()) {
            out.push_back(instance_palette_[i]);
        }
    }
    return out;
}

std::size_t SemanticBitmapMask::apply_ai_class_suggestions(const std::uint8_t* suggested_labels,
                                                           std::size_t count) {
    if (empty() || !suggested_labels || count != layer_bits_.size()) {
        return 0;
    }
    std::size_t will_paint = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t s = suggested_labels[i];
        if ((layer_bits_[i] & kBitManual) != 0) continue; // Rule R-03: NEVER touch Manual pixels!
        if ((layer_bits_[i] & kAllSemanticClassBitMask) == 0 && s != kUnassignedLabel &&
            s <= static_cast<std::uint8_t>(kSemanticClassCount)) {
            ++will_paint;
        }
    }
    if (will_paint == 0) {
        return 0;
    }
    push_undo_snapshot();
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t s = suggested_labels[i];
        if ((layer_bits_[i] & kBitManual) != 0) continue;
        if ((layer_bits_[i] & kAllSemanticClassBitMask) == 0 && s != kUnassignedLabel &&
            s <= static_cast<std::uint8_t>(kSemanticClassCount)) {
            write_pixel_index(i, s, 0, false, MaskPaintMode::AutoOrthogonal, true);
        }
    }
    ++revision_;
    return will_paint;
}

std::size_t SemanticBitmapMask::paint_pixel_indices(const std::vector<std::size_t>& pixel_indices,
                                                    std::uint8_t label,
                                                    std::uint16_t instance_idx,
                                                    bool protect_assigned,
                                                    MaskPaintMode mode,
                                                    bool tag_as_ai) {
    if (empty() || pixel_indices.empty()) return 0;
    const std::uint8_t clamped_lbl = (label <= static_cast<std::uint8_t>(kSemanticClassCount)) ? label : kUnassignedLabel;

    push_undo_snapshot();
    std::size_t painted = 0;
    const std::size_t total = layer_bits_.size();
    for (std::size_t idx : pixel_indices) {
        if (idx >= total) continue;
        const LayerBits before_b = layer_bits_[idx];
        const std::uint64_t before_ib = instance_bits_[idx];
        write_pixel_index(idx, clamped_lbl, instance_idx, protect_assigned, mode, tag_as_ai);
        if (layer_bits_[idx] != before_b || instance_bits_[idx] != before_ib) {
            ++painted;
        }
    }
    if (painted > 0) ++revision_;
    return painted;
}

} // namespace observe::core

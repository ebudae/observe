#include "observe/core/bitmap_mask.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <utility>

namespace observe::core {

SemanticBitmapMask::SemanticBitmapMask(int width, int height) {
    reset(width, height);
}

void SemanticBitmapMask::reset(int width, int height) {
    width_ = std::max(0, width);
    height_ = std::max(0, height);
    const std::size_t count = static_cast<std::size_t>(width_) * static_cast<std::size_t>(height_);
    class_map_.assign(count, kUnassignedLabel);
    instance_map_.assign(count, 0);
    instance_palette_.assign(1, "");
    undo_stack_.clear();
    redo_stack_.clear();
    ++revision_;
}

bool SemanticBitmapMask::load_class_buffer(int width, int height, const std::uint8_t* data) {
    if (width <= 0 || height <= 0 || !data) {
        return false;
    }
    reset(width, height);
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    for (std::size_t i = 0; i < count; ++i) {
        class_map_[i] = (data[i] <= static_cast<std::uint8_t>(kSemanticClassCount)) ? data[i] : kUnassignedLabel;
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
        instance_map_[i] = (indices[i] <= max_idx && class_map_[i] != kUnassignedLabel) ? indices[i] : 0;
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
    undo_stack_.push_back({class_map_, instance_map_});
    redo_stack_.clear();
}

bool SemanticBitmapMask::undo() {
    if (undo_stack_.empty()) return false;
    redo_stack_.push_back({std::move(class_map_), std::move(instance_map_)});
    auto snap = std::move(undo_stack_.back());
    undo_stack_.pop_back();
    class_map_ = std::move(snap.class_map);
    instance_map_ = std::move(snap.instance_map);
    ++revision_;
    return true;
}

bool SemanticBitmapMask::redo() {
    if (redo_stack_.empty()) return false;
    undo_stack_.push_back({std::move(class_map_), std::move(instance_map_)});
    auto snap = std::move(redo_stack_.back());
    redo_stack_.pop_back();
    class_map_ = std::move(snap.class_map);
    instance_map_ = std::move(snap.instance_map);
    ++revision_;
    return true;
}

void SemanticBitmapMask::write_pixel(int x, int y,
                                     std::uint8_t label,
                                     std::uint16_t instance_idx,
                                     bool protect_assigned) noexcept {
    if (x < 0 || y < 0 || x >= width_ || y >= height_) return;
    const std::size_t idx = static_cast<std::size_t>(y) * width_ + static_cast<std::size_t>(x);
    if (protect_assigned && label != kUnassignedLabel && class_map_[idx] != kUnassignedLabel) {
        return;
    }
    class_map_[idx] = label;
    instance_map_[idx] = (label == kUnassignedLabel) ? 0 : instance_idx;
}

void SemanticBitmapMask::clear_all() {
    if (empty()) return;
    push_undo_snapshot();
    std::fill(class_map_.begin(), class_map_.end(), kUnassignedLabel);
    std::fill(instance_map_.begin(), instance_map_.end(), 0);
    ++revision_;
}

void SemanticBitmapMask::fill_all(std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned) {
    if (empty()) return;
    push_undo_snapshot();
    const std::uint16_t final_inst = (label == kUnassignedLabel) ? 0 : instance_idx;
    const std::size_t count = class_map_.size();
    for (std::size_t i = 0; i < count; ++i) {
        if (protect_assigned && label != kUnassignedLabel && class_map_[i] != kUnassignedLabel) {
            continue;
        }
        class_map_[i] = label;
        instance_map_[i] = final_inst;
    }
    ++revision_;
}

void SemanticBitmapMask::paint_disc(float cx, float cy, float radius_px,
                                    std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned) {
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
                write_pixel(x, y, label, instance_idx, protect_assigned);
            }
        }
    }
    ++revision_;
}

void SemanticBitmapMask::paint_stroke(float x0, float y0, float x1, float y1, float radius_px,
                                      std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned) {
    if (empty()) return;
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float dist = std::sqrt(dx * dx + dy * dy);
    const float step = std::max(1.0f, radius_px * 0.35f);
    const int steps = std::max(1, static_cast<int>(std::ceil(dist / step)));

    for (int s = 0; s <= steps; ++s) {
        const float t = static_cast<float>(s) / static_cast<float>(steps);
        paint_disc(x0 + dx * t, y0 + dy * t, radius_px, label, instance_idx, protect_assigned);
    }
}

void SemanticBitmapMask::paint_rect(int x0, int y0, int x1, int y1,
                                    std::uint8_t label, std::uint16_t instance_idx, bool protect_assigned) {
    if (empty()) return;
    const int min_x = std::clamp(std::min(x0, x1), 0, width_ - 1);
    const int max_x = std::clamp(std::max(x0, x1), 0, width_ - 1);
    const int min_y = std::clamp(std::min(y0, y1), 0, height_ - 1);
    const int max_y = std::clamp(std::max(y0, y1), 0, height_ - 1);

    for (int y = min_y; y <= max_y; ++y) {
        for (int x = min_x; x <= max_x; ++x) {
            write_pixel(x, y, label, instance_idx, protect_assigned);
        }
    }
    ++revision_;
}

void SemanticBitmapMask::paint_polygon_uv(const std::vector<glm::vec2>& polygon_uv,
                                          std::uint8_t label,
                                          std::uint16_t instance_idx,
                                          bool protect_assigned) {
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
                write_pixel(x, y, label, instance_idx, protect_assigned);
            }
        }
    }
    ++revision_;
}

std::size_t SemanticBitmapMask::flood_fill(int seed_x, int seed_y,
                                           std::uint8_t label, std::uint16_t instance_idx) {
    if (empty() || seed_x < 0 || seed_y < 0 || seed_x >= width_ || seed_y >= height_) {
        return 0;
    }

    const std::size_t seed_idx = static_cast<std::size_t>(seed_y) * width_ + static_cast<std::size_t>(seed_x);
    const std::uint8_t target_label = class_map_[seed_idx];
    const std::uint16_t target_inst = instance_map_[seed_idx];
    const std::uint16_t final_inst = (label == kUnassignedLabel) ? 0 : instance_idx;
    if (target_label == label && target_inst == final_inst) {
        return 0;
    }

    std::queue<std::pair<int, int>> q;
    q.emplace(seed_x, seed_y);
    class_map_[seed_idx] = label;
    instance_map_[seed_idx] = final_inst;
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
            if (class_map_[nidx] == target_label && instance_map_[nidx] == target_inst) {
                class_map_[nidx] = label;
                instance_map_[nidx] = final_inst;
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

    // Layer z-priority: background classes first, foreground/specific instances on top
    auto layer_priority = [](SemanticClass cls) -> int {
        switch (cls) {
            case SemanticClass::Sky: return 0;
            case SemanticClass::Ground: return 1;
            case SemanticClass::Static: return 2;
            case SemanticClass::Repetitive: return 3;
            case SemanticClass::Tree: return 4;
            case SemanticClass::Identified: return 5;
            case SemanticClass::Reflective: return 6;
            case SemanticClass::Intermittent: return 7;
            case SemanticClass::Dynamic: return 8;
            case SemanticClass::Person: return 9;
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
        paint_polygon_uv(reg->polygon_uv, lbl, inst, false);
    }
}

std::array<std::size_t, kSemanticClassCount + 1> SemanticBitmapMask::count_pixels_by_label() const noexcept {
    std::array<std::size_t, kSemanticClassCount + 1> counts{};
    for (std::uint8_t lbl : class_map_) {
        if (lbl <= static_cast<std::uint8_t>(kSemanticClassCount)) {
            ++counts[lbl];
        }
    }
    return counts;
}

std::vector<std::string> SemanticBitmapMask::active_instance_ids() const {
    std::vector<bool> used(instance_palette_.size(), false);
    const std::size_t count = std::min(class_map_.size(), instance_map_.size());
    for (std::size_t i = 0; i < count; ++i) {
        if (class_map_[i] == kUnassignedLabel) continue;
        const std::uint16_t idx = instance_map_[i];
        if (idx > 0 && idx < used.size()) {
            used[idx] = true;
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
    if (empty() || !suggested_labels || count != class_map_.size()) {
        return 0;
    }
    std::size_t will_paint = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint8_t s = suggested_labels[i];
        if (class_map_[i] == kUnassignedLabel && s != kUnassignedLabel &&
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
        if (class_map_[i] == kUnassignedLabel && s != kUnassignedLabel &&
            s <= static_cast<std::uint8_t>(kSemanticClassCount)) {
            class_map_[i] = s;
            instance_map_[i] = 0;
        }
    }
    ++revision_;
    return will_paint;
}

std::size_t SemanticBitmapMask::paint_pixel_indices(const std::vector<std::size_t>& pixel_indices,
                                                    std::uint8_t label,
                                                    std::uint16_t instance_idx,
                                                    bool protect_assigned) {
    if (empty() || pixel_indices.empty()) return 0;
    const std::uint8_t clamped_lbl = (label <= static_cast<std::uint8_t>(kSemanticClassCount)) ? label : kUnassignedLabel;
    const std::uint16_t final_inst = (clamped_lbl == kUnassignedLabel || instance_idx >= instance_palette_.size()) ? 0 : instance_idx;

    push_undo_snapshot();
    std::size_t painted = 0;
    const std::size_t total = class_map_.size();
    for (std::size_t idx : pixel_indices) {
        if (idx >= total) continue;
        if (protect_assigned && clamped_lbl != kUnassignedLabel && class_map_[idx] != kUnassignedLabel) continue;
        class_map_[idx] = clamped_lbl;
        instance_map_[idx] = final_inst;
        ++painted;
    }
    if (painted > 0) ++revision_;
    return painted;
}

} // namespace observe::core

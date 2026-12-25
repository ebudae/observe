#include "asset_importers.hpp"
#include "observe/core/path_utf8.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <GL/gl.h>

#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

// STB_IMAGE_IMPLEMENTATION lives in observe::sfm (libs/sfm/src/feature_extractor.cpp) to avoid duplicate symbols.
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <vector>

namespace observe::app {

std::optional<ImportedModelResult> import_3d_model_file(
    const std::filesystem::path& file_path,
    observe::core::ModelLayer layer,
    std::string* error_out) {
    Assimp::Importer importer;
    const unsigned int flags =
        aiProcess_Triangulate |
        aiProcess_JoinIdenticalVertices |
        aiProcess_PreTransformVertices |
        aiProcess_SortByPType;

    const aiScene* scene = importer.ReadFile(observe::core::path_to_utf8(file_path), flags);
    if (!scene || !scene->mRootNode || scene->mNumMeshes == 0) {
        if (error_out) {
            *error_out = std::string("Assimp error: ") + importer.GetErrorString();
        }
        return std::nullopt;
    }

    ImportedModelResult result;
    result.model.id = "mdl-" + sanitize_filename_component(observe::core::path_to_utf8(file_path.stem()));
    result.model.name = observe::core::path_to_utf8(file_path.filename());
    result.model.layer = layer;
    result.model.mesh_file_path = observe::core::path_to_utf8(file_path);
    result.bbox_min = glm::vec3(std::numeric_limits<float>::max());
    result.bbox_max = glm::vec3(std::numeric_limits<float>::lowest());

    std::size_t total_verts = 0;
    for (unsigned int m = 0; m < scene->mNumMeshes; ++m) {
        total_verts += scene->mMeshes[m]->mNumVertices;
    }
    if (total_verts == 0) {
        result.bbox_min = glm::vec3(-1.0f);
        result.bbox_max = glm::vec3(1.0f);
        return result;
    }

    // Keep preview mesh responsive for huge meshes by capping point extraction separately
    const std::size_t point_stride = std::max<std::size_t>(1, total_verts / 8000);

    for (unsigned int m = 0; m < scene->mNumMeshes; ++m) {
        const aiMesh* mesh = scene->mMeshes[m];
        const auto base_vertex = static_cast<std::uint32_t>(result.model.preview.vertices.size());

        for (unsigned int v = 0; v < mesh->mNumVertices; ++v) {
            const aiVector3D& p = mesh->mVertices[v];
            const glm::vec3 pos(p.x, p.y, p.z);
            result.model.preview.vertices.push_back(pos);
            result.bbox_min = glm::min(result.bbox_min, pos);
            result.bbox_max = glm::max(result.bbox_max, pos);

            if ((v % point_stride) == 0) {
                observe::core::EnvironmentPoint ep;
                ep.position = glm::dvec3(pos);
                if (mesh->HasVertexColors(0)) {
                    const aiColor4D& c = mesh->mColors[0][v];
                    ep.color = {c.r, c.g, c.b};
                } else {
                    ep.color = {0.78f, 0.82f, 0.88f};
                }
                ep.semantic_class = (layer == observe::core::ModelLayer::Foliage)
                    ? observe::core::SemanticClass::Tree
                    : observe::core::SemanticClass::Static;
                result.extracted_points.push_back(std::move(ep));
            }
        }

        for (unsigned int f = 0; f < mesh->mNumFaces; ++f) {
            const aiFace& face = mesh->mFaces[f];
            if (face.mNumIndices == 3) {
                result.model.preview.indices.push_back(base_vertex + face.mIndices[0]);
                result.model.preview.indices.push_back(base_vertex + face.mIndices[1]);
                result.model.preview.indices.push_back(base_vertex + face.mIndices[2]);
                ++result.triangle_count;
            }
        }
    }

    return result;
}

std::string sanitize_filename_component(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (unsigned char c : raw) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_';
        out.push_back(ok ? static_cast<char>(c) : '_');
    }
    while (!out.empty() && (out.front() == '_' || out.front() == '.')) out.erase(out.begin());
    while (!out.empty() && (out.back() == '_' || out.back() == '.')) out.pop_back();
    return out.empty() ? std::string("item") : out;
}

bool probe_photo_dimensions(const std::filesystem::path& file_path, int& out_w, int& out_h) {
    // Read header bytes via std::ifstream for full Windows Unicode path support
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) return false;
    std::vector<unsigned char> buf(262144);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const auto n = static_cast<int>(ifs.gcount());
    if (n <= 0) return false;
    int comp = 0;
    if (stbi_info_from_memory(buf.data(), n, &out_w, &out_h, &comp) == 1) {
        return true;
    }
    // Fallback for files whose SOF header lies past 256 KB
    ifs.clear();
    ifs.seekg(0, std::ios::end);
    const std::streamsize full_sz = ifs.tellg();
    if (full_sz > n && full_sz <= 64 * 1024 * 1024) {
        ifs.seekg(0, std::ios::beg);
        buf.resize(static_cast<std::size_t>(full_sz));
        if (ifs.read(reinterpret_cast<char*>(buf.data()), full_sz)) {
            return stbi_info_from_memory(buf.data(), static_cast<int>(full_sz), &out_w, &out_h, &comp) == 1;
        }
    }
    return false;
}

namespace {

void stbi_write_to_vector(void* context, void* data, int size) {
    if (!context || !data || size <= 0) return;
    auto* vec = static_cast<std::vector<unsigned char>*>(context);
    const auto* bytes = static_cast<const unsigned char*>(data);
    vec->insert(vec->end(), bytes, bytes + size);
}

std::filesystem::path companion_instance_path(const std::filesystem::path& class_png_path) {
    std::filesystem::path p = class_png_path;
    p.replace_extension(".oinst");
    return p;
}

} // namespace

bool save_class_mask_png(const observe::core::SemanticBitmapMask& mask,
                         const std::filesystem::path& output_path,
                         std::string* error_out) {
    if (mask.empty()) {
        if (error_out) *error_out = "Bitmap mask is empty";
        return false;
    }
    std::error_code ec;
    if (output_path.has_parent_path()) {
        std::filesystem::create_directories(output_path.parent_path(), ec);
    }

    std::vector<unsigned char> png_bytes;
    png_bytes.reserve(static_cast<std::size_t>(mask.width()) * mask.height() / 4 + 1024);
    const int ok = stbi_write_png_to_func(&stbi_write_to_vector,
                                          &png_bytes,
                                          mask.width(),
                                          mask.height(),
                                          1,
                                          mask.class_map().data(),
                                          mask.width());
    if (ok == 0 || png_bytes.empty()) {
        if (error_out) *error_out = "Failed to encode PNG mask: " + observe::core::path_to_utf8(output_path);
        return false;
    }
    {
        std::ofstream ofs(output_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (error_out) *error_out = "Failed to open PNG mask for writing: " + observe::core::path_to_utf8(output_path);
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(png_bytes.data()), static_cast<std::streamsize>(png_bytes.size()));
        if (!ofs.good()) {
            if (error_out) *error_out = "Failed to write PNG mask: " + observe::core::path_to_utf8(output_path);
            return false;
        }
    }

    // Persist companion panoptic instance map + palette (.oinst) if any InstanceId exists
    const std::filesystem::path inst_path = companion_instance_path(output_path);
    const auto& palette = mask.instance_palette();
    if (palette.size() > 1) {
        std::ofstream iofs(inst_path, std::ios::binary | std::ios::trunc);
        if (iofs.is_open()) {
            const std::uint32_t magic = 0x314E494Fu; // "OIN1"
            const std::int32_t w = mask.width();
            const std::int32_t h = mask.height();
            const std::uint32_t pal_count = static_cast<std::uint32_t>(palette.size());
            iofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            iofs.write(reinterpret_cast<const char*>(&w), sizeof(w));
            iofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
            iofs.write(reinterpret_cast<const char*>(&pal_count), sizeof(pal_count));
            for (const auto& entry : palette) {
                const std::uint32_t len = static_cast<std::uint32_t>(entry.size());
                iofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
                if (len > 0) iofs.write(entry.data(), static_cast<std::streamsize>(len));
            }
            iofs.write(reinterpret_cast<const char*>(mask.instance_map().data()),
                       static_cast<std::streamsize>(mask.instance_map().size() * sizeof(std::uint16_t)));
        }
    } else {
        std::filesystem::remove(inst_path, ec);
    }

    // Persist compact RLE-compressed 64-bit Orthogonal Multi-Layer Bit-Tensor (.obits, magic "OBT1")
    // whenever any pixel carries multi-layer bits, Manual/AI provenance, overrides, or multi-instance bits.
    std::filesystem::path bits_path = output_path;
    bits_path.replace_extension(".obits");
    if (mask.has_extended_bit_tensor_data()) {
        std::ofstream bofs(bits_path, std::ios::binary | std::ios::trunc);
        if (bofs.is_open()) {
            auto write_rle_u64 = [&](const std::vector<std::uint64_t>& data) {
                std::vector<std::pair<std::uint32_t, std::uint64_t>> runs;
                runs.reserve(data.size() / 16u + 16u);
                std::size_t i = 0;
                while (i < data.size()) {
                    const std::uint64_t v = data[i];
                    std::uint32_t cnt = 1;
                    while (i + cnt < data.size() && data[i + cnt] == v && cnt < 0xFFFFFFFFu) {
                        ++cnt;
                    }
                    runs.emplace_back(cnt, v);
                    i += cnt;
                }
                const std::uint32_t num_runs = static_cast<std::uint32_t>(runs.size());
                bofs.write(reinterpret_cast<const char*>(&num_runs), sizeof(num_runs));
                for (const auto& [cnt, v] : runs) {
                    bofs.write(reinterpret_cast<const char*>(&cnt), sizeof(cnt));
                    bofs.write(reinterpret_cast<const char*>(&v), sizeof(v));
                }
            };

            const std::uint32_t magic = 0x3154424Fu; // "OBT1"
            const std::int32_t w = mask.width();
            const std::int32_t h = mask.height();
            const std::uint32_t pal_count = static_cast<std::uint32_t>(palette.size());
            bofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            bofs.write(reinterpret_cast<const char*>(&w), sizeof(w));
            bofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
            bofs.write(reinterpret_cast<const char*>(&pal_count), sizeof(pal_count));
            for (const auto& entry : palette) {
                const std::uint32_t len = static_cast<std::uint32_t>(entry.size());
                bofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
                if (len > 0) bofs.write(entry.data(), static_cast<std::streamsize>(len));
            }
            write_rle_u64(mask.layer_bits());
            write_rle_u64(mask.instance_bits());
        }
    } else {
        std::filesystem::remove(bits_path, ec);
    }
    return true;
}

bool load_class_mask_png(observe::core::SemanticBitmapMask& mask,
                         const std::filesystem::path& input_path,
                         std::string* error_out) {
    std::ifstream ifs(input_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (error_out) *error_out = "Failed to open PNG mask: " + observe::core::path_to_utf8(input_path);
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 64 * 1024 * 1024) {
        if (error_out) *error_out = "Invalid PNG mask size: " + observe::core::path_to_utf8(input_path);
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<unsigned char> png_bytes(static_cast<std::size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(png_bytes.data()), sz)) {
        if (error_out) *error_out = "Failed to read PNG mask: " + observe::core::path_to_utf8(input_path);
        return false;
    }

    int w = 0, h = 0, comp = 0;
    unsigned char* data = stbi_load_from_memory(png_bytes.data(), static_cast<int>(png_bytes.size()), &w, &h, &comp, 1);
    if (!data) {
        if (error_out) *error_out = "Failed to decode PNG mask: " + observe::core::path_to_utf8(input_path);
        return false;
    }
    const bool ok = mask.load_class_buffer(w, h, data);
    stbi_image_free(data);

    // Load companion panoptic instance map (.oinst) if present
    if (ok) {
        const std::filesystem::path inst_path = companion_instance_path(input_path);
        std::ifstream iifs(inst_path, std::ios::binary);
        if (iifs.is_open()) {
            std::uint32_t magic = 0;
            std::int32_t iw = 0, ih = 0;
            std::uint32_t pal_count = 0;
            iifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
            iifs.read(reinterpret_cast<char*>(&iw), sizeof(iw));
            iifs.read(reinterpret_cast<char*>(&ih), sizeof(ih));
            iifs.read(reinterpret_cast<char*>(&pal_count), sizeof(pal_count));
            if (iifs && magic == 0x314E494Fu && iw == w && ih == h && pal_count >= 1 && pal_count <= 65535u) {
                std::vector<std::string> palette;
                palette.reserve(pal_count);
                bool pal_ok = true;
                for (std::uint32_t i = 0; i < pal_count; ++i) {
                    std::uint32_t len = 0;
                    iifs.read(reinterpret_cast<char*>(&len), sizeof(len));
                    if (!iifs || len > 1024u) {
                        pal_ok = false;
                        break;
                    }
                    std::string s(len, '\0');
                    if (len > 0) iifs.read(s.data(), static_cast<std::streamsize>(len));
                    if (!iifs) {
                        pal_ok = false;
                        break;
                    }
                    palette.push_back(std::move(s));
                }
                if (pal_ok) {
                    std::vector<std::uint16_t> imap(static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
                    iifs.read(reinterpret_cast<char*>(imap.data()),
                              static_cast<std::streamsize>(imap.size() * sizeof(std::uint16_t)));
                    if (iifs) {
                        mask.load_instance_buffer(w, h, imap.data(), palette);
                    }
                }
            }
        }

        // Load companion 64-bit RLE Bit-Tensor (.obits) if present (restores all orthogonal layers + multi-instances!)
        std::filesystem::path bits_path = input_path;
        bits_path.replace_extension(".obits");
        std::ifstream bifs(bits_path, std::ios::binary);
        if (bifs.is_open()) {
            std::uint32_t magic = 0;
            std::int32_t bw = 0, bh = 0;
            std::uint32_t pal_count = 0;
            bifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
            bifs.read(reinterpret_cast<char*>(&bw), sizeof(bw));
            bifs.read(reinterpret_cast<char*>(&bh), sizeof(bh));
            bifs.read(reinterpret_cast<char*>(&pal_count), sizeof(pal_count));
            if (bifs && magic == 0x3154424Fu && bw == w && bh == h && pal_count >= 1 && pal_count <= 65535u) {
                std::vector<std::string> palette;
                palette.reserve(pal_count);
                bool pal_ok = true;
                for (std::uint32_t i = 0; i < pal_count; ++i) {
                    std::uint32_t len = 0;
                    bifs.read(reinterpret_cast<char*>(&len), sizeof(len));
                    if (!bifs || len > 1024u) { pal_ok = false; break; }
                    std::string s(len, '\0');
                    if (len > 0) bifs.read(s.data(), static_cast<std::streamsize>(len));
                    if (!bifs) { pal_ok = false; break; }
                    palette.push_back(std::move(s));
                }
                const std::size_t npix = static_cast<std::size_t>(bw) * static_cast<std::size_t>(bh);
                auto read_rle_u64 = [&](std::vector<std::uint64_t>& out_vec) -> bool {
                    std::uint32_t num_runs = 0;
                    bifs.read(reinterpret_cast<char*>(&num_runs), sizeof(num_runs));
                    if (!bifs || num_runs > npix) return false;
                    out_vec.clear();
                    out_vec.reserve(npix);
                    for (std::uint32_t r = 0; r < num_runs; ++r) {
                        std::uint32_t cnt = 0;
                        std::uint64_t val = 0;
                        bifs.read(reinterpret_cast<char*>(&cnt), sizeof(cnt));
                        bifs.read(reinterpret_cast<char*>(&val), sizeof(val));
                        if (!bifs || out_vec.size() + cnt > npix) return false;
                        out_vec.insert(out_vec.end(), cnt, val);
                    }
                    return out_vec.size() == npix;
                };
                if (pal_ok) {
                    std::vector<std::uint64_t> lbits, ibits;
                    if (read_rle_u64(lbits) && read_rle_u64(ibits)) {
                        mask.load_bit_tensor(bw, bh, lbits.data(), ibits.data(), palette);
                    }
                }
            }
        }
    }
    return ok;
}

namespace {

std::uint32_t upload_rgba_texture(const unsigned char* pixels, int w, int h) {
    GLuint tex = 0;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    glBindTexture(GL_TEXTURE_2D, 0);
    return static_cast<std::uint32_t>(tex);
}

// Downsample image cleanly to max_dim and apply JPEG EXIF Orientation (3=180, 6=90 CW, 8=90 CCW)
std::vector<unsigned char> downsample_and_orient_rgba(const unsigned char* src,
                                                      int sw,
                                                      int sh,
                                                      int max_dim,
                                                      int exif_orientation,
                                                      int& out_w,
                                                      int& out_h) {
    if (!src || sw <= 0 || sh <= 0 || max_dim <= 0) {
        out_w = 0;
        out_h = 0;
        return {};
    }
    int dw = sw;
    int dh = sh;
    float scale = 1.0f;
    if (sw > max_dim || sh > max_dim) {
        scale = static_cast<float>(max_dim) / static_cast<float>(std::max(sw, sh));
        dw = std::max(1, static_cast<int>(std::round(static_cast<float>(sw) * scale)));
        dh = std::max(1, static_cast<int>(std::round(static_cast<float>(sh) * scale)));
    }

    std::vector<unsigned char> tmp(static_cast<std::size_t>(dw) * dh * 4);
    for (int y = 0; y < dh; ++y) {
        const int sy = std::min(sh - 1, static_cast<int>((static_cast<float>(y) + 0.5f) / scale));
        for (int x = 0; x < dw; ++x) {
            const int sx = std::min(sw - 1, static_cast<int>((static_cast<float>(x) + 0.5f) / scale));
            const std::size_t di = (static_cast<std::size_t>(y) * dw + x) * 4;
            const std::size_t si = (static_cast<std::size_t>(sy) * sw + sx) * 4;
            tmp[di + 0] = src[si + 0];
            tmp[di + 1] = src[si + 1];
            tmp[di + 2] = src[si + 2];
            tmp[di + 3] = src[si + 3];
        }
    }

    if (exif_orientation == 6) {
        // 90 deg CW: (x, y) -> (dh - 1 - y, x)
        out_w = dh;
        out_h = dw;
        std::vector<unsigned char> rot(static_cast<std::size_t>(out_w) * out_h * 4);
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                const int rx = dh - 1 - y;
                const int ry = x;
                const std::size_t si = (static_cast<std::size_t>(y) * dw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(ry) * out_w + rx) * 4;
                rot[di + 0] = tmp[si + 0]; rot[di + 1] = tmp[si + 1];
                rot[di + 2] = tmp[si + 2]; rot[di + 3] = tmp[si + 3];
            }
        }
        return rot;
    }
    if (exif_orientation == 8) {
        // 90 deg CCW: (x, y) -> (y, dw - 1 - x)
        out_w = dh;
        out_h = dw;
        std::vector<unsigned char> rot(static_cast<std::size_t>(out_w) * out_h * 4);
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                const int rx = y;
                const int ry = dw - 1 - x;
                const std::size_t si = (static_cast<std::size_t>(y) * dw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(ry) * out_w + rx) * 4;
                rot[di + 0] = tmp[si + 0]; rot[di + 1] = tmp[si + 1];
                rot[di + 2] = tmp[si + 2]; rot[di + 3] = tmp[si + 3];
            }
        }
        return rot;
    }
    if (exif_orientation == 3) {
        // 180 deg
        out_w = dw;
        out_h = dh;
        std::vector<unsigned char> rot(static_cast<std::size_t>(out_w) * out_h * 4);
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                const int rx = dw - 1 - x;
                const int ry = dh - 1 - y;
                const std::size_t si = (static_cast<std::size_t>(y) * dw + x) * 4;
                const std::size_t di = (static_cast<std::size_t>(ry) * out_w + rx) * 4;
                rot[di + 0] = tmp[si + 0]; rot[di + 1] = tmp[si + 1];
                rot[di + 2] = tmp[si + 2]; rot[di + 3] = tmp[si + 3];
            }
        }
        return rot;
    }

    out_w = dw;
    out_h = dh;
    return tmp;
}

struct DecodedPixels {
    std::vector<unsigned char> rgba;
    int width = 0;
    int height = 0;
    bool is_placeholder = false;
    double sharpness_score = -1.0;
};

struct ThumbCacheHeader {
    std::uint32_t magic = 0x4F544842u; // "OTHB"
    std::uint32_t version = 1u;
    std::int32_t width = 0;
    std::int32_t height = 0;
    std::uint64_t source_size = 0;
    std::int64_t source_mtime = 0;
    double sharpness_score = -1.0;
};

std::uint64_t fnv1a_64(const std::string& s) noexcept {
    std::uint64_t h = 14695981039346656037ull;
    for (unsigned char c : s) {
        h ^= static_cast<std::uint64_t>(c);
        h *= 1099511628211ull;
    }
    return h;
}

std::filesystem::path resolve_photo_path(const std::string& file_path,
                                         const std::filesystem::path& project_root) {
    std::error_code ec;
    std::filesystem::path resolved = observe::core::path_from_utf8(file_path);
    if (resolved.is_relative() && !project_root.empty()) {
        const auto candidate = project_root / resolved;
        if (std::filesystem::exists(candidate, ec) && !ec) {
            return candidate;
        }
        // Fallback: if project stored a repo-relative path (e.g. datasets/x/images/a.jpg),
        // walk up a few parent directories from project_root before giving up.
        std::filesystem::path anc = project_root;
        for (int up = 0; up < 3; ++up) {
            if (!anc.has_parent_path()) break;
            const auto next = anc.parent_path();
            if (next == anc) break;
            anc = next;
            ec.clear();
            const auto cand_up = anc / resolved;
            if (std::filesystem::exists(cand_up, ec) && !ec) {
                return cand_up;
            }
        }
    }
    return resolved;
}

std::filesystem::path get_thumb_cache_file(const std::filesystem::path& resolved_photo,
                                           const std::filesystem::path& project_root) {
    std::error_code ec;
    std::filesystem::path cache_dir;
    if (!project_root.empty() && std::filesystem::exists(project_root, ec) && !ec) {
        cache_dir = project_root / ".observe_thumbs";
    } else {
        const auto tmp = std::filesystem::temp_directory_path(ec);
        if (ec || tmp.empty()) return {};
        cache_dir = tmp / "observe_thumb_cache";
    }

    std::filesystem::path norm = resolved_photo.lexically_normal();
    const std::uint64_t hash = fnv1a_64(observe::core::path_to_utf8(norm));
    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << hash << ".othumb";
    return cache_dir / oss.str();
}

bool read_thumb_disk_cache(const std::filesystem::path& cache_file,
                           std::uint64_t source_size,
                           std::int64_t source_mtime,
                           DecodedPixels& out) {
    if (cache_file.empty()) return false;
    std::ifstream in(cache_file, std::ios::binary);
    if (!in.is_open()) return false;

    ThumbCacheHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!in || hdr.magic != 0x4F544842u || hdr.version != 1u) return false;
    if (hdr.source_size != source_size || hdr.source_mtime != source_mtime) return false;
    if (hdr.width <= 0 || hdr.height <= 0 || hdr.width > 512 || hdr.height > 512) return false;

    const std::size_t byte_count = static_cast<std::size_t>(hdr.width) * static_cast<std::size_t>(hdr.height) * 4u;
    out.rgba.resize(byte_count);
    in.read(reinterpret_cast<char*>(out.rgba.data()), static_cast<std::streamsize>(byte_count));
    if (!in) {
        out.rgba.clear();
        return false;
    }

    out.width = hdr.width;
    out.height = hdr.height;
    out.sharpness_score = hdr.sharpness_score;
    out.is_placeholder = false;
    return true;
}

void write_thumb_disk_cache(const std::filesystem::path& cache_file,
                            std::uint64_t source_size,
                            std::int64_t source_mtime,
                            const DecodedPixels& data) {
    if (cache_file.empty() || data.rgba.empty() || data.width <= 0 || data.height <= 0) return;

    std::error_code ec;
    std::filesystem::create_directories(cache_file.parent_path(), ec);
    if (ec) return;

    // Write to per-thread temp file then atomically rename to avoid readers seeing partial files
    const auto tid_hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
    std::filesystem::path tmp_file = cache_file;
    tmp_file += "." + std::to_string(tid_hash) + ".tmp";

    {
        std::ofstream out(tmp_file, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return;

        ThumbCacheHeader hdr{};
        hdr.width = data.width;
        hdr.height = data.height;
        hdr.source_size = source_size;
        hdr.source_mtime = source_mtime;
        hdr.sharpness_score = data.sharpness_score;
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char*>(data.rgba.data()),
                  static_cast<std::streamsize>(data.rgba.size()));
        if (!out) {
            out.close();
            std::filesystem::remove(tmp_file, ec);
            return;
        }
    }

    std::filesystem::rename(tmp_file, cache_file, ec);
    if (ec) {
        // On Windows, rename over an existing file can fail if raced; remove temp cleanly
        std::filesystem::remove(cache_file, ec);
        ec.clear();
        std::filesystem::rename(tmp_file, cache_file, ec);
        if (ec) {
            std::filesystem::remove(tmp_file, ec);
        }
    }
}

DecodedPixels decode_photo_pixels_with_cap(const std::string& file_path,
                                           const std::filesystem::path& project_root,
                                           int max_dim,
                                           bool use_disk_cache) {
    DecodedPixels decoded;
    if (file_path.empty()) return decoded;

    std::error_code ec;
    const std::filesystem::path resolved = resolve_photo_path(file_path, project_root);
    if (!std::filesystem::exists(resolved, ec) || ec) {
        return decoded;
    }

    std::uint64_t src_size = 0;
    std::int64_t src_mtime = 0;
    std::filesystem::path cache_file;
    if (use_disk_cache) {
        src_size = std::filesystem::file_size(resolved, ec);
        if (ec) src_size = 0;
        ec.clear();
        const auto wt = std::filesystem::last_write_time(resolved, ec);
        if (!ec) {
            src_mtime = static_cast<std::int64_t>(wt.time_since_epoch().count());
        }
        cache_file = get_thumb_cache_file(resolved, project_root);
        if (read_thumb_disk_cache(cache_file, src_size, src_mtime, decoded)) {
            return decoded;
        }
    }

    // Single sequential read supports Unicode Windows paths and avoids opening NTFS files twice
    std::ifstream in(resolved, std::ios::binary | std::ios::ate);
    if (!in.is_open()) return decoded;
    const std::streamsize sz = in.tellg();
    if (sz <= 0 || sz > 256 * 1024 * 1024) return decoded;
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> raw_bytes(static_cast<std::size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(raw_bytes.data()), sz)) {
        return decoded;
    }

    const auto exif = observe::core::parse_jpeg_exif_bytes(raw_bytes.data(), raw_bytes.size());
    int sw = 0, sh = 0, comp = 0;
    if (unsigned char* data = stbi_load_from_memory(raw_bytes.data(),
                                                    static_cast<int>(raw_bytes.size()),
                                                    &sw,
                                                    &sh,
                                                    &comp,
                                                    4)) {
        // Compute full-resolution sharpness (Laplacian variance) on a center <= 512x512 crop
        const int cw = std::min(sw, 512);
        const int ch = std::min(sh, 512);
        const int ox = (sw - cw) / 2;
        const int oy = (sh - ch) / 2;
        std::vector<std::uint8_t> gray(static_cast<std::size_t>(cw) * ch);
        for (int y = 0; y < ch; ++y) {
            for (int x = 0; x < cw; ++x) {
                const std::size_t si = (static_cast<std::size_t>(oy + y) * sw + (ox + x)) * 4;
                const int lum = (77 * data[si + 0] + 150 * data[si + 1] + 29 * data[si + 2]) >> 8;
                gray[static_cast<std::size_t>(y) * cw + x] = static_cast<std::uint8_t>(lum);
            }
        }
        decoded.sharpness_score = observe::core::compute_laplacian_variance(gray.data(), cw, ch);

        int dw = 0, dh = 0;
        decoded.rgba = downsample_and_orient_rgba(data, sw, sh, max_dim, exif.orientation, dw, dh);
        stbi_image_free(data);
        decoded.width = dw;
        decoded.height = dh;
        decoded.is_placeholder = false;

        if (use_disk_cache && !cache_file.empty()) {
            write_thumb_disk_cache(cache_file, src_size, src_mtime, decoded);
        }
    }
    return decoded;
}

} // namespace

bool decode_photo_rgba_for_mask(const observe::core::Photo& photo,
                                const std::filesystem::path& project_root,
                                int target_w,
                                int target_h,
                                std::vector<unsigned char>& out_rgba) {
    out_rgba.clear();
    if (target_w <= 0 || target_h <= 0 || photo.file_path.empty()) return false;
    const DecodedPixels dec = decode_photo_pixels_with_cap(photo.file_path, project_root,
                                                           std::max(target_w, target_h), false);
    if (dec.rgba.empty() || dec.width <= 0 || dec.height <= 0 || dec.is_placeholder) {
        return false;
    }
    out_rgba.resize(static_cast<std::size_t>(target_w) * static_cast<std::size_t>(target_h) * 4u);
    for (int y = 0; y < target_h; ++y) {
        const int sy = std::min(dec.height - 1, (y * dec.height) / target_h);
        for (int x = 0; x < target_w; ++x) {
            const int sx = std::min(dec.width - 1, (x * dec.width) / target_w);
            const std::size_t si = (static_cast<std::size_t>(sy) * dec.width + sx) * 4u;
            const std::size_t di = (static_cast<std::size_t>(y) * target_w + x) * 4u;
            out_rgba[di + 0] = dec.rgba[si + 0];
            out_rgba[di + 1] = dec.rgba[si + 1];
            out_rgba[di + 2] = dec.rgba[si + 2];
            out_rgba[di + 3] = dec.rgba[si + 3];
        }
    }
    return true;
}

namespace {

// Generates a stylized placeholder photograph (pure CPU, safe to run on background worker threads)
DecodedPixels make_demo_placeholder_pixels(const std::string& photo_id, float cam_x, int w, int h) {
    DecodedPixels out;
    out.width = w;
    out.height = h;
    out.is_placeholder = true;
    out.rgba.assign(static_cast<std::size_t>(w) * h * 4, 255);

    const bool is_south = (photo_id.find("s0") != std::string::npos);
    const float parallax = std::clamp(cam_x * 0.032f, -0.22f, 0.22f);
    const float warm_tint = is_south ? 0.10f : -0.02f;

    for (int y = 0; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            float r = 0.14f, g = 0.17f, b = 0.22f;

            if (v < 0.26f) {
                const float t = v / 0.26f;
                const float sun_u = is_south ? (0.72f - parallax) : (0.28f - parallax);
                const float sun_glow = std::max(0.0f, 1.0f - std::abs(u - sun_u) * 3.5f) * 0.18f;
                r = (is_south ? (0.30f + 0.22f * t) : (0.14f + 0.18f * t)) + sun_glow;
                g = (is_south ? (0.34f + 0.18f * t) : (0.30f + 0.22f * t)) + sun_glow * 0.85f;
                b = (is_south ? (0.46f + 0.14f * t) : (0.56f + 0.16f * t)) + sun_glow * 0.4f;
            } else if (v >= 0.72f) {
                const float depth = 0.25f + (v - 0.72f) * 4.2f;
                const float tile_x = (u - 0.5f) / depth * 2.2f + cam_x * 0.35f;
                const float tile_z = 1.0f / depth * 2.2f;
                const int cx = static_cast<int>(std::floor(tile_x));
                const int cz = static_cast<int>(std::floor(tile_z));
                const float checker = ((cx + cz) & 1) == 0 ? 1.0f : 0.84f;
                r = (0.35f + warm_tint) * checker;
                g = 0.31f * checker;
                b = 0.27f * checker;
            } else {
                r = 0.26f + warm_tint * 0.5f;
                g = 0.27f;
                b = 0.30f;
                const float fu = u - parallax * 0.7f;
                if (fu > 0.12f && fu < 0.88f && v > 0.28f && v < 0.58f) {
                    const float arch_u = std::fmod((fu - 0.12f) * 6.5f + 10.0f, 1.0f);
                    if (arch_u > 0.22f && arch_u < 0.78f && v > 0.34f) {
                        r = 0.15f;
                        g = 0.16f;
                        b = 0.20f;
                    } else {
                        r = 0.39f + warm_tint * 0.4f;
                        g = 0.37f;
                        b = 0.40f;
                    }
                }
            }

            const float statue_u = 0.50f - parallax * 0.25f;
            if (std::abs(u - statue_u) < 0.055f && v > 0.36f && v < 0.72f) {
                const float rim = 0.85f + 0.25f * ((u - statue_u) / 0.055f);
                r = 0.58f * rim;
                g = 0.50f * rim;
                b = 0.26f * rim;
            }

            const float van_u = 0.79f - parallax * 0.55f;
            if (!is_south && std::abs(u - van_u) < 0.11f && v > 0.56f && v < 0.75f) {
                r = 0.52f;
                g = 0.36f;
                b = 0.24f;
            }

            const float tree_l = 0.10f - parallax * 0.45f;
            if (std::abs(u - tree_l) < 0.07f && v > 0.30f && v < 0.72f) {
                r = 0.18f;
                g = 0.42f;
                b = 0.22f;
            }

            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
            out.rgba[idx + 0] = static_cast<unsigned char>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
            out.rgba[idx + 1] = static_cast<unsigned char>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
            out.rgba[idx + 2] = static_cast<unsigned char>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
            out.rgba[idx + 3] = 255;
        }
    }
    return out;
}

float extract_demo_cam_x(const observe::core::Photo& photo) noexcept {
    if (photo.computed_pose.has_value()) {
        return static_cast<float>(photo.computed_pose->position.x);
    }
    if (photo.prior_pose.has_value()) {
        return static_cast<float>(photo.prior_pose->position.x);
    }
    return 0.0f;
}

} // namespace

PhotoTextureCache::~PhotoTextureCache() {
    shutdown();
}

void PhotoTextureCache::ensure_workers_started() {
    std::lock_guard<std::mutex> lock(queue_mtx_);
    if (workers_started_ || stopping_) return;
    workers_started_ = true;
    const unsigned int hw = std::thread::hardware_concurrency();
    const unsigned int count = std::clamp(hw > 1 ? hw - 1 : 2u, 2u, 8u);
    workers_.reserve(count);
    for (unsigned int i = 0; i < count; ++i) {
        workers_.emplace_back([this]() { worker_loop(); });
    }
}

void PhotoTextureCache::worker_loop() {
    while (true) {
        ThumbJob job;
        {
            std::unique_lock<std::mutex> lock(queue_mtx_);
            queue_cv_.wait(lock, [this]() { return stopping_ || !pending_jobs_.empty(); });
            if (stopping_) return;
            job = std::move(pending_jobs_.front());
            pending_jobs_.pop_front();
            ++active_workers_;
        }

        // Skip stale jobs from an old project right away
        bool stale = false;
        {
            std::lock_guard<std::mutex> lock(queue_mtx_);
            stale = (job.generation != generation_);
        }

        DecodedPixels px;
        if (!stale) {
            try {
                px = decode_photo_pixels_with_cap(job.file_path, job.project_root, 180, true);
                if (px.rgba.empty() && job.upload_to_gpu) {
                    px = make_demo_placeholder_pixels(job.photo_id, job.demo_cam_x, 240, 180);
                }
            } catch (...) {
                px = {};
            }
        }

        {
            std::lock_guard<std::mutex> lock(queue_mtx_);
            if (active_workers_ > 0) --active_workers_;
            if (!stale && job.generation == generation_) {
                if (px.sharpness_score >= 0.0 && !job.photo_id.empty()) {
                    completed_sharpness_.push_back({job.photo_id, px.sharpness_score, job.generation});
                }
                if (job.upload_to_gpu && !px.rgba.empty()) {
                    DecodedThumb done;
                    done.key = std::move(job.key);
                    done.photo_id = std::move(job.photo_id);
                    done.rgba = std::move(px.rgba);
                    done.width = px.width;
                    done.height = px.height;
                    done.is_placeholder = px.is_placeholder;
                    done.sharpness_score = px.sharpness_score;
                    done.generation = job.generation;
                    completed_thumbs_.push_back(std::move(done));
                }
            }
        }
    }
}

void PhotoTextureCache::begin_frame(int max_thumb_uploads_per_frame) {
    std::vector<DecodedThumb> ready;
    std::uint64_t current_gen = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        current_gen = generation_;
        if (!completed_thumbs_.empty()) {
            const std::size_t take = std::min<std::size_t>(
                completed_thumbs_.size(),
                static_cast<std::size_t>(std::max(1, max_thumb_uploads_per_frame)));
            ready.reserve(take);
            for (std::size_t i = 0; i < take; ++i) {
                ready.push_back(std::move(completed_thumbs_[i]));
            }
            completed_thumbs_.erase(completed_thumbs_.begin(),
                                    completed_thumbs_.begin() + static_cast<std::ptrdiff_t>(take));
        }
    }

    for (auto& item : ready) {
        if (item.generation != current_gen || item.rgba.empty()) continue;
        if (thumb_cache_.find(item.key) != thumb_cache_.end()) continue;

        LoadedTexture tex;
        tex.gl_id = upload_rgba_texture(item.rgba.data(), item.width, item.height);
        tex.width = item.width;
        tex.height = item.height;
        tex.is_placeholder = item.is_placeholder;
        tex.sharpness_score = item.sharpness_score;
        thumb_cache_.emplace(std::move(item.key), tex);
    }
}

const LoadedTexture* PhotoTextureCache::get_thumbnail_lazy(const observe::core::Photo& photo,
                                                           const std::filesystem::path& project_root) {
    const std::string key = photo.id + "|" + photo.file_path;
    if (auto it = thumb_cache_.find(key); it != thumb_cache_.end()) {
        return &it->second;
    }

    ensure_workers_started();
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        if (in_flight_keys_.insert(key).second) {
            ThumbJob job;
            job.key = key;
            job.photo_id = photo.id;
            job.file_path = photo.file_path;
            job.project_root = project_root;
            job.demo_cam_x = extract_demo_cam_x(photo);
            job.generation = generation_;
            job.upload_to_gpu = true;
            pending_jobs_.push_back(std::move(job));
            queue_cv_.notify_one();
        }
    }
    return nullptr;
}

void PhotoTextureCache::enqueue_background_analysis(const std::vector<observe::core::Photo>& photos,
                                                    const std::filesystem::path& project_root) {
    if (photos.empty()) return;
    ensure_workers_started();
    std::lock_guard<std::mutex> lock(queue_mtx_);
    bool any = false;
    for (const auto& photo : photos) {
        if (photo.sharpness_score >= 0.0 || photo.file_path.empty()) continue;
        const std::string key = photo.id + "|" + photo.file_path;
        if (thumb_cache_.find(key) != thumb_cache_.end()) continue;
        if (in_flight_keys_.find(key) != in_flight_keys_.end()) continue;
        if (!analyzed_keys_.insert(key).second) continue;

        ThumbJob job;
        job.key = key;
        job.photo_id = photo.id;
        job.file_path = photo.file_path;
        job.project_root = project_root;
        job.demo_cam_x = 0.0f;
        job.generation = generation_;
        job.upload_to_gpu = false; // Compute sharpness + write .othumb cache without saturating VRAM
        pending_jobs_.push_back(std::move(job));
        any = true;
    }
    if (any) {
        queue_cv_.notify_all();
    }
}

std::size_t PhotoTextureCache::drain_completed_sharpness(observe::core::Project& project) {
    std::vector<SharpnessResult> items;
    std::uint64_t current_gen = 0;
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        current_gen = generation_;
        if (completed_sharpness_.empty()) return 0;
        items.swap(completed_sharpness_);
    }

    std::size_t updated = 0;
    for (const auto& r : items) {
        if (r.generation != current_gen || r.sharpness_score < 0.0) continue;
        if (auto* ph = project.find_photo(r.photo_id)) {
            if (ph->sharpness_score < 0.0) {
                ph->sharpness_score = r.sharpness_score;
                ++updated;
            }
        }
    }
    return updated;
}

std::size_t PhotoTextureCache::pending_thumbnail_count() const {
    std::lock_guard<std::mutex> lock(queue_mtx_);
    return pending_jobs_.size() + active_workers_ + completed_thumbs_.size();
}

const LoadedTexture& PhotoTextureCache::get_or_load(const observe::core::Photo& photo,
                                                    const std::filesystem::path& project_root) {
    const std::string key = photo.id + "|" + photo.file_path;
    if (active_full_key_ == key && active_full_tex_.gl_id != 0) {
        return active_full_tex_;
    }

    if (active_full_tex_.gl_id != 0) {
        const GLuint old_id = static_cast<GLuint>(active_full_tex_.gl_id);
        glDeleteTextures(1, &old_id);
        active_full_tex_ = LoadedTexture{};
    }

    DecodedPixels px = decode_photo_pixels_with_cap(photo.file_path, project_root, 1600, false);
    if (px.rgba.empty()) {
        px = make_demo_placeholder_pixels(photo.id, extract_demo_cam_x(photo), 640, 480);
    }

    LoadedTexture loaded;
    loaded.gl_id = upload_rgba_texture(px.rgba.data(), px.width, px.height);
    loaded.width = px.width;
    loaded.height = px.height;
    loaded.is_placeholder = px.is_placeholder;
    loaded.sharpness_score = px.sharpness_score;

    active_full_key_ = key;
    active_full_tex_ = loaded;
    return active_full_tex_;
}

const LoadedTexture& PhotoTextureCache::get_or_load_secondary(const observe::core::Photo& photo,
                                                              const std::filesystem::path& project_root) {
    const std::string key = photo.id + "|" + photo.file_path;
    if (secondary_full_key_ == key && secondary_full_tex_.gl_id != 0) {
        return secondary_full_tex_;
    }
    if (active_full_key_ == key && active_full_tex_.gl_id != 0) {
        return active_full_tex_;
    }

    if (secondary_full_tex_.gl_id != 0) {
        const GLuint old_id = static_cast<GLuint>(secondary_full_tex_.gl_id);
        glDeleteTextures(1, &old_id);
        secondary_full_tex_ = LoadedTexture{};
    }

    DecodedPixels px = decode_photo_pixels_with_cap(photo.file_path, project_root, 1400, false);
    if (px.rgba.empty()) {
        px = make_demo_placeholder_pixels(photo.id, extract_demo_cam_x(photo), 640, 480);
    }

    LoadedTexture loaded;
    loaded.gl_id = upload_rgba_texture(px.rgba.data(), px.width, px.height);
    loaded.width = px.width;
    loaded.height = px.height;
    loaded.is_placeholder = px.is_placeholder;
    loaded.sharpness_score = px.sharpness_score;

    secondary_full_key_ = key;
    secondary_full_tex_ = loaded;
    return secondary_full_tex_;
}

const LoadedTexture* PhotoTextureCache::get_mesh_texture(const std::string& texture_path,
                                                         const std::filesystem::path& project_root) {
    if (texture_path.empty()) return nullptr;
    const std::filesystem::path resolved = resolve_photo_path(texture_path, project_root);
    const std::string key = observe::core::path_to_utf8(resolved);
    if (auto it = mesh_tex_cache_.find(key); it != mesh_tex_cache_.end()) {
        return it->second.gl_id != 0 ? &it->second : nullptr;
    }

    LoadedTexture loaded;
    std::error_code ec;
    if (std::filesystem::exists(resolved, ec) && !ec) {
        std::ifstream in(resolved, std::ios::binary | std::ios::ate);
        if (in.is_open()) {
            const std::streamsize sz = in.tellg();
            if (sz > 0 && sz <= 256 * 1024 * 1024) {
                in.seekg(0, std::ios::beg);
                std::vector<std::uint8_t> raw(static_cast<std::size_t>(sz));
                if (in.read(reinterpret_cast<char*>(raw.data()), sz)) {
                    int w = 0, h = 0, comp = 0;
                    if (unsigned char* px = stbi_load_from_memory(raw.data(), static_cast<int>(raw.size()), &w, &h, &comp, 4)) {
                        GLint max_tex = 4096;
                        glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max_tex);
                        max_tex = std::clamp(max_tex, 1024, 8192);
                        if (w > max_tex || h > max_tex) {
                            int dw = 0, dh = 0;
                            auto scaled = downsample_and_orient_rgba(px, w, h, max_tex, 1, dw, dh);
                            stbi_image_free(px);
                            if (!scaled.empty()) {
                                loaded.gl_id = upload_rgba_texture(scaled.data(), dw, dh);
                                loaded.width = dw;
                                loaded.height = dh;
                            }
                        } else {
                            loaded.gl_id = upload_rgba_texture(px, w, h);
                            loaded.width = w;
                            loaded.height = h;
                            stbi_image_free(px);
                        }
                    }
                }
            }
        }
    }

    auto [it, _] = mesh_tex_cache_.emplace(key, loaded);
    return it->second.gl_id != 0 ? &it->second : nullptr;
}

void PhotoTextureCache::invalidate_mesh_texture(const std::string& texture_path) {
    if (texture_path.empty()) return;
    for (auto it = mesh_tex_cache_.begin(); it != mesh_tex_cache_.end(); ) {
        if (it->first == texture_path || it->first.find(texture_path) != std::string::npos) {
            if (it->second.gl_id != 0) {
                const GLuint id = static_cast<GLuint>(it->second.gl_id);
                glDeleteTextures(1, &id);
            }
            it = mesh_tex_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

void PhotoTextureCache::clear() {
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        ++generation_;
        pending_jobs_.clear();
        in_flight_keys_.clear();
        analyzed_keys_.clear();
        completed_thumbs_.clear();
        completed_sharpness_.clear();
    }

    for (auto& [_, tex] : thumb_cache_) {
        if (tex.gl_id != 0) {
            const GLuint id = static_cast<GLuint>(tex.gl_id);
            glDeleteTextures(1, &id);
        }
    }
    thumb_cache_.clear();

    for (auto& [_, tex] : mesh_tex_cache_) {
        if (tex.gl_id != 0) {
            const GLuint id = static_cast<GLuint>(tex.gl_id);
            glDeleteTextures(1, &id);
        }
    }
    mesh_tex_cache_.clear();

    if (active_full_tex_.gl_id != 0) {
        const GLuint id = static_cast<GLuint>(active_full_tex_.gl_id);
        glDeleteTextures(1, &id);
        active_full_tex_ = LoadedTexture{};
    }
    active_full_key_.clear();
    if (secondary_full_tex_.gl_id != 0) {
        const GLuint id = static_cast<GLuint>(secondary_full_tex_.gl_id);
        glDeleteTextures(1, &id);
        secondary_full_tex_ = LoadedTexture{};
    }
    secondary_full_key_.clear();
}

void PhotoTextureCache::shutdown() {
    {
        std::lock_guard<std::mutex> lock(queue_mtx_);
        stopping_ = true;
        ++generation_;
        pending_jobs_.clear();
        in_flight_keys_.clear();
        analyzed_keys_.clear();
        completed_thumbs_.clear();
        completed_sharpness_.clear();
    }
    queue_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
    workers_started_ = false;
    clear();
}

} // namespace observe::app

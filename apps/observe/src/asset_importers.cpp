#include "asset_importers.hpp"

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

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <limits>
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

    const aiScene* scene = importer.ReadFile(file_path.string(), flags);
    if (!scene || !scene->mRootNode || scene->mNumMeshes == 0) {
        if (error_out) {
            *error_out = std::string("Assimp error: ") + importer.GetErrorString();
        }
        return std::nullopt;
    }

    ImportedModelResult result;
    result.model.id = "mdl-" + file_path.stem().string();
    result.model.name = file_path.filename().string();
    result.model.layer = layer;
    result.model.mesh_file_path = file_path.string();
    result.bbox_min = glm::vec3(std::numeric_limits<float>::max());
    result.bbox_max = glm::vec3(std::numeric_limits<float>::lowest());

    std::size_t total_verts = 0;
    for (unsigned int m = 0; m < scene->mNumMeshes; ++m) {
        total_verts += scene->mMeshes[m]->mNumVertices;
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

bool probe_photo_dimensions(const std::filesystem::path& file_path, int& out_w, int& out_h) {
    int comp = 0;
    if (stbi_info(file_path.string().c_str(), &out_w, &out_h, &comp) == 1) {
        return true;
    }
    return false;
}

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
    const int ok = stbi_write_png(output_path.string().c_str(),
                                  mask.width(),
                                  mask.height(),
                                  1,
                                  mask.class_map().data(),
                                  mask.width());
    if (ok == 0) {
        if (error_out) *error_out = "Failed to write PNG mask: " + output_path.string();
        return false;
    }
    return true;
}

bool load_class_mask_png(observe::core::SemanticBitmapMask& mask,
                         const std::filesystem::path& input_path,
                         std::string* error_out) {
    int w = 0, h = 0, comp = 0;
    unsigned char* data = stbi_load(input_path.string().c_str(), &w, &h, &comp, 1);
    if (!data) {
        if (error_out) *error_out = "Failed to load PNG mask: " + input_path.string();
        return false;
    }
    const bool ok = mask.load_class_buffer(w, h, data);
    stbi_image_free(data);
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

LoadedTexture load_photo_texture_with_cap(const observe::core::Photo& photo,
                                          const std::filesystem::path& project_root,
                                          int max_dim) {
    std::error_code ec;
    std::filesystem::path resolved(photo.file_path);
    if (resolved.is_relative() && !project_root.empty()) {
        const auto candidate = project_root / resolved;
        if (std::filesystem::exists(candidate, ec) && !ec) {
            resolved = candidate;
        }
    }

    LoadedTexture loaded;
    if (!photo.file_path.empty() && std::filesystem::exists(resolved, ec) && !ec) {
        const auto exif = observe::core::read_jpeg_exif_file(resolved);
        int sw = 0, sh = 0, comp = 0;
        if (unsigned char* data = stbi_load(resolved.string().c_str(), &sw, &sh, &comp, 4)) {
            // Compute full-resolution sharpness (Laplacian variance) on a center <= 512x512 crop (~1ms, zero extra disk I/O)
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
            loaded.sharpness_score = observe::core::compute_laplacian_variance(gray.data(), cw, ch);

            int dw = 0, dh = 0;
            auto scaled = downsample_and_orient_rgba(data, sw, sh, max_dim, exif.orientation, dw, dh);
            stbi_image_free(data);
            loaded.gl_id = upload_rgba_texture(scaled.data(), dw, dh);
            loaded.width = dw;
            loaded.height = dh;
            loaded.is_placeholder = false;
        }
    }
    return loaded;
}

// Generates a stylized placeholder photograph with distinct parallax/camera angle per demo photo
LoadedTexture make_demo_placeholder_texture(const observe::core::Photo& photo) {
    constexpr int w = 640;
    constexpr int h = 480;
    std::vector<unsigned char> px(static_cast<std::size_t>(w) * h * 4, 255);

    const bool is_south = (photo.id.find("s0") != std::string::npos);

    // Derive camera parallax shift from photo pose X coordinate so each demo photo looks visibly distinct
    float cam_x = 0.0f;
    if (photo.computed_pose.has_value()) {
        cam_x = static_cast<float>(photo.computed_pose->position.x);
    } else if (photo.prior_pose.has_value()) {
        cam_x = static_cast<float>(photo.prior_pose->position.x);
    }
    const float parallax = std::clamp(cam_x * 0.032f, -0.22f, 0.22f);
    const float warm_tint = is_south ? 0.10f : -0.02f;

    for (int y = 0; y < h; ++y) {
        const float v = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(w);
            float r = 0.14f, g = 0.17f, b = 0.22f;

            if (v < 0.26f) {
                // Sky gradient with directional sun glow depending on camera angle
                const float t = v / 0.26f;
                const float sun_u = is_south ? (0.72f - parallax) : (0.28f - parallax);
                const float sun_glow = std::max(0.0f, 1.0f - std::abs(u - sun_u) * 3.5f) * 0.18f;
                r = (is_south ? (0.30f + 0.22f * t) : (0.14f + 0.18f * t)) + sun_glow;
                g = (is_south ? (0.34f + 0.18f * t) : (0.30f + 0.22f * t)) + sun_glow * 0.85f;
                b = (is_south ? (0.46f + 0.14f * t) : (0.56f + 0.16f * t)) + sun_glow * 0.4f;
            } else if (v >= 0.72f) {
                // Perspective stone plaza tiles shifting with camera X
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
                // Background facade wall & shifted arches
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

            // Central statue silhouette (subtle parallax in foreground)
            const float statue_u = 0.50f - parallax * 0.25f;
            if (std::abs(u - statue_u) < 0.055f && v > 0.36f && v < 0.72f) {
                const float rim = 0.85f + 0.25f * ((u - statue_u) / 0.055f);
                r = 0.58f * rim;
                g = 0.50f * rim;
                b = 0.26f * rim;
            }

            // Parked van silhouette in north session (foreground right parallax)
            const float van_u = 0.79f - parallax * 0.55f;
            if (!is_south && std::abs(u - van_u) < 0.11f && v > 0.56f && v < 0.75f) {
                r = 0.52f;
                g = 0.36f;
                b = 0.24f;
            }

            // Trees at left/right flanks
            const float tree_l = 0.10f - parallax * 0.45f;
            if (std::abs(u - tree_l) < 0.07f && v > 0.30f && v < 0.72f) {
                r = 0.18f;
                g = 0.42f;
                b = 0.22f;
            }

            const std::size_t idx = (static_cast<std::size_t>(y) * w + x) * 4;
            px[idx + 0] = static_cast<unsigned char>(std::clamp(r, 0.0f, 1.0f) * 255.0f);
            px[idx + 1] = static_cast<unsigned char>(std::clamp(g, 0.0f, 1.0f) * 255.0f);
            px[idx + 2] = static_cast<unsigned char>(std::clamp(b, 0.0f, 1.0f) * 255.0f);
            px[idx + 3] = 255;
        }
    }

    LoadedTexture tex;
    tex.gl_id = upload_rgba_texture(px.data(), w, h);
    tex.width = w;
    tex.height = h;
    tex.is_placeholder = true;
    return tex;
}

} // namespace

PhotoTextureCache::~PhotoTextureCache() {
    clear();
}

void PhotoTextureCache::begin_frame(int max_thumb_loads_per_frame) {
    thumb_budget_remaining_ = std::max(1, max_thumb_loads_per_frame);
}

const LoadedTexture* PhotoTextureCache::get_thumbnail_lazy(const observe::core::Photo& photo,
                                                           const std::filesystem::path& project_root) {
    const std::string key = photo.id + "|" + photo.file_path;
    if (auto it = thumb_cache_.find(key); it != thumb_cache_.end()) {
        return &it->second;
    }
    if (thumb_budget_remaining_ <= 0) {
        return nullptr;
    }
    --thumb_budget_remaining_;

    LoadedTexture loaded = load_photo_texture_with_cap(photo, project_root, 180);
    if (loaded.gl_id == 0) {
        loaded = make_demo_placeholder_texture(photo);
    }

    auto [it, _] = thumb_cache_.emplace(key, loaded);
    return &it->second;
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

    LoadedTexture loaded = load_photo_texture_with_cap(photo, project_root, 1600);
    if (loaded.gl_id == 0) {
        loaded = make_demo_placeholder_texture(photo);
    }

    active_full_key_ = key;
    active_full_tex_ = loaded;
    return active_full_tex_;
}

void PhotoTextureCache::clear() {
    for (auto& [_, tex] : thumb_cache_) {
        if (tex.gl_id != 0) {
            const GLuint id = static_cast<GLuint>(tex.gl_id);
            glDeleteTextures(1, &id);
        }
    }
    thumb_cache_.clear();

    if (active_full_tex_.gl_id != 0) {
        const GLuint id = static_cast<GLuint>(active_full_tex_.gl_id);
        glDeleteTextures(1, &id);
        active_full_tex_ = LoadedTexture{};
    }
    active_full_key_.clear();
}

} // namespace observe::app

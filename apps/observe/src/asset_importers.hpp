#pragma once

#include "observe/core/environment.hpp"
#include "observe/core/project.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace observe::app {

struct ImportedModelResult {
    observe::core::ModelAsset model;
    std::vector<observe::core::EnvironmentPoint> extracted_points; // Populated for point clouds or sampled vertices
    glm::vec3 bbox_min{0.0f};
    glm::vec3 bbox_max{0.0f};
    std::size_t triangle_count = 0;
};

[[nodiscard]] std::optional<ImportedModelResult> import_3d_model_file(
    const std::filesystem::path& file_path,
    observe::core::ModelLayer layer,
    std::string* error_out = nullptr);

[[nodiscard]] bool probe_photo_dimensions(const std::filesystem::path& file_path, int& out_w, int& out_h);
[[nodiscard]] bool decode_photo_rgba_for_mask(const observe::core::Photo& photo,
                                              const std::filesystem::path& project_root,
                                              int target_w,
                                              int target_h,
                                              std::vector<unsigned char>& out_rgba);
[[nodiscard]] std::string sanitize_filename_component(std::string_view raw);

// Saves/loads an indexed 8-bit grayscale PNG (0=Base/Unassigned, 1..10=classes) plus optional companion .oinst panoptic instance map.
bool save_class_mask_png(const observe::core::SemanticBitmapMask& mask,
                         const std::filesystem::path& output_path,
                         std::string* error_out = nullptr);
bool load_class_mask_png(observe::core::SemanticBitmapMask& mask,
                         const std::filesystem::path& input_path,
                         std::string* error_out = nullptr);

struct LoadedTexture {
    std::uint32_t gl_id = 0;
    int width = 0;
    int height = 0;
    bool is_placeholder = false;
    double sharpness_score = -1.0; // Computed on center full-res crop during image load
};

class PhotoTextureCache {
public:
    ~PhotoTextureCache();

    // Uploads ready background-decoded thumbnails to OpenGL (non-blocking; call once per frame on GL thread).
    void begin_frame(int max_thumb_uploads_per_frame = 32);

    // Lightweight thumbnail (~180px max) for scrollable strips and 3D frustum previews.
    // Returns cached GPU texture immediately if ready; otherwise queues async background decode + disk cache lookup.
    const LoadedTexture* get_thumbnail_lazy(const observe::core::Photo& photo,
                                            const std::filesystem::path& project_root);

    // Enqueues background sharpness + disk-cache analysis for all photos without uploading 200+ textures to VRAM.
    void enqueue_background_analysis(const std::vector<observe::core::Photo>& photos,
                                     const std::filesystem::path& project_root);

    // Applies newly computed background sharpness scores onto project.photos (call once per frame).
    std::size_t drain_completed_sharpness(observe::core::Project& project);

    // Number of thumbnails or analysis jobs currently queued or running in background worker threads.
    [[nodiscard]] std::size_t pending_thumbnail_count() const;

    // High-res texture (~1600px max) for the single active photo in the 2D Layer Editor.
    const LoadedTexture& get_or_load(const observe::core::Photo& photo,
                                     const std::filesystem::path& project_root);
    // Second full-res slot for Side-by-Side Split View (2 photos simultaneously in Capas 2D).
    const LoadedTexture& get_or_load_secondary(const observe::core::Photo& photo,
                                               const std::filesystem::path& project_root);

    // Baked 3D mesh UV texture atlas loader & cache (full atlas resolution up to GPU limit).
    const LoadedTexture* get_mesh_texture(const std::string& texture_path,
                                          const std::filesystem::path& project_root);
    void invalidate_mesh_texture(const std::string& texture_path);

    void clear();
    void shutdown();

private:
    struct ThumbJob {
        std::string key;
        std::string photo_id;
        std::string file_path;
        std::filesystem::path project_root;
        float demo_cam_x = 0.0f;
        std::uint64_t generation = 0;
        bool upload_to_gpu = true;
    };

    struct DecodedThumb {
        std::string key;
        std::string photo_id;
        std::vector<unsigned char> rgba;
        int width = 0;
        int height = 0;
        bool is_placeholder = false;
        double sharpness_score = -1.0;
        std::uint64_t generation = 0;
    };

    struct SharpnessResult {
        std::string photo_id;
        double sharpness_score = -1.0;
        std::uint64_t generation = 0;
    };

    void ensure_workers_started();
    void worker_loop();

    std::unordered_map<std::string, LoadedTexture> thumb_cache_;
    std::unordered_map<std::string, LoadedTexture> mesh_tex_cache_;
    std::string active_full_key_;
    LoadedTexture active_full_tex_;
    std::string secondary_full_key_;
    LoadedTexture secondary_full_tex_;

    mutable std::mutex queue_mtx_;
    std::condition_variable queue_cv_;
    std::deque<ThumbJob> pending_jobs_;
    std::unordered_set<std::string> in_flight_keys_;
    std::unordered_set<std::string> analyzed_keys_;
    std::vector<DecodedThumb> completed_thumbs_;
    std::vector<SharpnessResult> completed_sharpness_;
    std::vector<std::thread> workers_;
    std::uint64_t generation_ = 1;
    std::size_t active_workers_ = 0;
    bool workers_started_ = false;
    bool stopping_ = false;
};

} // namespace observe::app

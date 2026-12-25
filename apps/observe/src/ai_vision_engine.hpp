#pragma once

#include "observe/core/project.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace observe::app {

struct AiSegmentOptions {
    bool vehicles_as_intermittent = true; // true = parked cars/bikes -> Intermittent; false -> Dynamic
    bool paint_static_background = false; // false = leave walls/buildings/tables as Base (0 -> Static)
    bool detect_sky = true;
    bool detect_ground = true;
    bool detect_trees = true;
    bool detect_people = true;
    bool detect_vehicles = true;
    bool detect_reflective = true;
    bool allow_heuristic_fallback = true; // Fallback to fast color/texture heuristic if ONNX model absent (Rule R-03)
};

struct AiSceneSegmentResult {
    bool ok = false;
    bool used_neural_model = false;
    std::string backend_name; // "DirectML GPU" | "CPU ONNX" | "Heuristica"
    std::string error;
    std::vector<std::uint8_t> labels; // mask_w * mask_h encoded SemanticClass labels (0 = unassigned)
    std::size_t person_px = 0;
    std::size_t vehicle_px = 0;
    std::size_t sky_px = 0;
    std::size_t tree_px = 0;
    std::size_t ground_px = 0;
    std::size_t reflective_px = 0;
    std::size_t static_px = 0;
    double elapsed_ms = 0.0;
};

struct AiSamPointPrompt {
    float x = 0.0f; // In mask pixel coordinates [0..mask_w)
    float y = 0.0f; // In mask pixel coordinates [0..mask_h)
    bool positive = true; // true = foreground (+1), false = background exclude (0)
};

struct AiSamClickResult {
    bool ok = false;
    std::string backend_name;
    std::string error;
    std::vector<std::size_t> pixel_indices; // Foreground pixel indices in (mask_w x mask_h)
    float iou_score = 0.0f;
    double elapsed_ms = 0.0;
};

struct AiDepthResult {
    bool ok = false;
    std::string backend_name; // "DirectML GPU" | "CPU ONNX"
    std::string error;
    int width = 0;
    int height = 0;
    std::vector<float> rel_inv_depth; // width * height affine-invariant relative inverse depth (higher = closer)
    float min_val = 0.0f;
    float max_val = 0.0f;
    double elapsed_ms = 0.0;
};

struct AiVisionStatus {
    bool onnx_compiled = false;
    bool directml_compiled = false;
    bool scene_model_present = false;
    bool sam_models_present = false;
    bool depth_model_present = false;
    bool scene_session_loaded = false;
    bool sam_session_loaded = false;
    bool depth_session_loaded = false;
    std::string active_provider = "Heuristica";
    std::filesystem::path models_dir;
};

// Decoupled C++20 ONNX Runtime + DirectML AI Vision Engine (MIT / Apache-2.0 only — Rules R-01 & R-03).
// Provides:
//   1. Full-scene 150-class ADE20K semantic segmentation (UPerNet-ConvNeXt-Tiny, MIT) -> Observe SemanticClass
//   2. 1-click promptable neural object segmentation (MobileSAM, Apache-2.0) with cached per-photo embeddings
//   3. Native WinHTTP model downloader to %APPDATA%\Observe\models\ with cancel & progress
class AiVisionEngine {
public:
    AiVisionEngine();
    ~AiVisionEngine();

    AiVisionEngine(const AiVisionEngine&) = delete;
    AiVisionEngine& operator=(const AiVisionEngine&) = delete;

    // Global shared instance for Observe desktop UI & background worker threads (thread-safe).
    static AiVisionEngine& instance();

    [[nodiscard]] static std::filesystem::path default_models_dir();
    [[nodiscard]] AiVisionStatus status() const;

    // Downloads missing MIT/Apache-2.0 ONNX models (ADE20K + MobileSAM) via native WinHTTP.
    bool download_missing_models(
        const std::atomic<bool>* cancel_flag = nullptr,
        const std::function<void(float progress, const std::string& detail)>& progress_cb = nullptr,
        std::string* error_out = nullptr);

    // Runs full-scene semantic segmentation on an RGBA photo buffer -> mask_w x mask_h label map.
    [[nodiscard]] AiSceneSegmentResult segment_scene_rgba(
        const unsigned char* rgba,
        int img_w,
        int img_h,
        int mask_w,
        int mask_h,
        const AiSegmentOptions& opts = {});

    // Runs MobileSAM 1-click neural segmentation on the photo (caches image embedding per photo_id).
    [[nodiscard]] AiSamClickResult segment_sam_points_rgba(
        const std::string& photo_id,
        const unsigned char* rgba,
        int img_w,
        int img_h,
        int mask_w,
        int mask_h,
        const std::vector<AiSamPointPrompt>& prompts);

    // Clears cached MobileSAM image embedding (e.g. on project switch).
    void clear_sam_cache();

    // Runs Depth Anything V2 Small (Apache-2.0) monocular depth estimation from interleaved RGB float [0..1]
    // (3 floats per pixel, img_w * img_h * 3) -> resampled relative inverse depth at (out_w x out_h).
    [[nodiscard]] AiDepthResult estimate_depth_rgb_f32(
        const float* rgb01,
        int img_w,
        int img_h,
        int out_w,
        int out_h);

    // Runs Depth Anything V2 Small (Apache-2.0) monocular depth estimation from RGBA uint8 [0..255].
    [[nodiscard]] AiDepthResult estimate_depth_rgba(
        const unsigned char* rgba,
        int img_w,
        int img_h,
        int out_w,
        int out_h);

    // Prints exact ONNX session tensor metadata (used by --test-ai diagnostics).
    [[nodiscard]] std::string inspect_loaded_models_report();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace observe::app

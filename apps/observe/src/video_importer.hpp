#pragma once

#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace observe::app {

struct VideoMetadata {
    bool ok = false;
    int width = 0;
    int height = 0;
    double duration_seconds = 0.0;
    double approx_fps = 0.0;
    std::string error;
};

struct VideoImportOptions {
    int target_frames = 150;        // Number of sharp frames to extract across video duration [4..600]
    double min_sharpness = 15.0;    // Minimum Laplacian variance to prefer (best frame per bucket is kept if above 0)
    int jpeg_quality = 92;          // Output JPEG quality [60..100]
    bool fast_seek = true;          // Jump temporally to each window & scan a short anti-blur burst (~10-20x faster)
    int burst_frames = 8;           // Frames inspected around each window center when fast_seek is enabled
};

struct VideoImportResult {
    bool ok = false;
    bool cancelled = false;
    std::string error;
    std::vector<std::filesystem::path> extracted_files;
    int total_frames_scanned = 0;
    int video_width = 0;
    int video_height = 0;
    double duration_seconds = 0.0;
    double avg_sharpness = 0.0;
    bool used_hardware_decode = false;
    bool used_fast_seek = false;
};

// Fast metadata-only probe (<50 ms) using Windows Media Foundation to inspect duration, resolution and FPS.
[[nodiscard]] VideoMetadata probe_video_metadata(const std::filesystem::path& video_path);

// Native OS video frame extractor (Windows Media Foundation on Win32, zero GPL/LGPL dependency - Rule R-01).
// Partitions the clip into `target_frames` uniform time windows and writes the single sharpest
// (highest 5-zone Laplacian variance) decoded frame from each window as a JPEG file in `output_dir`.
[[nodiscard]] VideoImportResult extract_sharp_frames_from_video(
    const std::filesystem::path& video_path,
    const std::filesystem::path& output_dir,
    const VideoImportOptions& options = {},
    const std::atomic<bool>* cancel_flag = nullptr,
    const std::function<void(float progress, const std::string& status)>& progress_cb = nullptr);

} // namespace observe::app

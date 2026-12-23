#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace observe::app {

struct VideoImportOptions {
    int target_frames = 60;         // Number of sharp frames to extract uniformly across video duration
    double min_sharpness = 15.0;    // Minimum Laplacian variance to prefer (best frame per bucket is kept if above 0)
    int jpeg_quality = 92;          // Output JPEG quality [60..100]
};

struct VideoImportResult {
    bool ok = false;
    std::string error;
    std::vector<std::filesystem::path> extracted_files;
    int total_frames_scanned = 0;
    int video_width = 0;
    int video_height = 0;
    double duration_seconds = 0.0;
    double avg_sharpness = 0.0;
};

// Native OS video frame extractor (Windows Media Foundation on Win32, zero GPL/LGPL dependency - Rule R-01).
// Partitions the clip into `target_frames` uniform time windows and writes the single sharpest
// (highest Laplacian variance) decoded frame from each window as a JPEG file in `output_dir`.
[[nodiscard]] VideoImportResult extract_sharp_frames_from_video(
    const std::filesystem::path& video_path,
    const std::filesystem::path& output_dir,
    const VideoImportOptions& options = {},
    const std::function<void(float progress, const std::string& status)>& progress_cb = nullptr);

} // namespace observe::app

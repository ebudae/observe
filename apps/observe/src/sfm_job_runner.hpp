#pragma once

#include "ai_vision_engine.hpp"
#include "video_importer.hpp"
#include "observe/core/project.hpp"
#include "observe/sfm/mesh_reconstructor.hpp"
#include "observe/sfm/mvs_dense.hpp"
#include "observe/sfm/sfm_engine.hpp"
#include "observe/sfm/texture_baker.hpp"

#include <atomic>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace observe::app {

enum class ComputeJobKind {
    None = 0,
    Sfm = 1,
    DenseMvs = 2,
    MeshReconstruct = 3,
    IslandStitchVisual = 4,
    TextureBake = 5,
    AiSegmentGroup = 6,
    AiModelDownload = 7,
    VideoImport = 8
};

struct VideoImportJobResult {
    std::string group_id;
    std::filesystem::path output_dir;
    bool replace_existing_photos = false;
    VideoImportResult import_res;
};

struct AiBatchPhotoMaskUpdate {
    std::string photo_id;
    int width = 0;
    int height = 0;
    std::vector<std::uint8_t> class_map;
    std::vector<observe::core::LayerBits> layer_bits;
    std::vector<std::uint64_t> instance_bits;
    std::vector<std::string> instance_palette;
    std::string saved_mask_rel_path;
};

struct AiBatchSegmentResult {
    bool success = false;
    bool cancelled = false;
    bool used_neural_model = false;
    std::string group_id;
    std::string backend_name;
    std::string summary;
    std::string error;
    std::size_t photos_processed = 0;
    std::size_t photos_updated = 0;
    std::size_t person_photos = 0;
    std::size_t vehicle_photos = 0;
    std::size_t sky_photos = 0;
    std::size_t tree_photos = 0;
    std::size_t ground_photos = 0;
    std::size_t reflective_photos = 0;
    double elapsed_seconds = 0.0;
    std::vector<AiBatchPhotoMaskUpdate> updates;
};

struct AiDownloadJobResult {
    bool success = false;
    bool cancelled = false;
    std::string summary;
    std::string error;
};

struct VisualStitchJobResult {
    std::string group_id;
    std::string island_a_id;
    std::string island_b_id;
    observe::sfm::IslandStitchResult stitch;
};

struct SfmProgressSnapshot {
    bool running = false;
    ComputeJobKind job_kind = ComputeJobKind::None;
    float fraction = 0.0f;
    std::string stage;
    std::string detail;
    std::string group_id;
};

// Runs heavy photogrammetry compute (SfM, Semantic Dense MVS, TSDF Mesh) on a background worker thread
// so the UI stays 100% responsive with live progress & cancel (Rule R-08).
class SfmJobRunner {
public:
    SfmJobRunner() = default;
    ~SfmJobRunner();

    SfmJobRunner(const SfmJobRunner&) = delete;
    SfmJobRunner& operator=(const SfmJobRunner&) = delete;

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] SfmProgressSnapshot progress() const;

    // Launches an async SfM job on a snapshot copy of Project. Returns false if a job is already running.
    bool start(observe::core::Project project_snapshot,
               std::string group_id,
               std::filesystem::path project_root,
               observe::sfm::SfmOptions options = {});

    // Launches an async Semantic PatchMatch Dense MVS job.
    bool start_dense_mvs(observe::core::Project project_snapshot,
                         std::string group_id,
                         std::filesystem::path project_root,
                         observe::sfm::MvsDenseOptions options = {});

    // Launches an async TSDF Surface Mesh Reconstruction job.
    bool start_mesh_reconstruct(observe::core::Project project_snapshot,
                                std::string group_id,
                                observe::sfm::MeshReconstructOptions options = {});

    // Launches an async standalone #InstanceId Sub-Mesh extraction job.
    bool start_instance_submesh(observe::core::Project project_snapshot,
                                std::string group_id,
                                std::string instance_id,
                                observe::sfm::MeshReconstructOptions options = {});

    // Launches an async cross-island RootSIFT visual stitch job.
    bool start_visual_island_stitch(observe::core::Project project_snapshot,
                                    std::string group_id,
                                    std::filesystem::path project_root,
                                    std::string island_a_id,
                                    std::string island_b_id);

    // Launches an async UV Photographic Texture Atlas Bake job.
    bool start_texture_bake(observe::core::Project project_snapshot,
                            std::string group_id,
                            std::filesystem::path project_root,
                            std::filesystem::path out_atlas_png,
                            observe::sfm::TextureBakeOptions options = {});

    // Launches an async batch AI semantic pre-segmentation pass over all active photos in a group (Rules R-03 & R-08).
    bool start_ai_segment_group(observe::core::Project project_snapshot,
                                std::string group_id,
                                std::filesystem::path project_root,
                                AiSegmentOptions options = {},
                                bool skip_reviewed = true);

    // Launches an async WinHTTP download of missing MIT/Apache-2.0 ONNX vision models.
    bool start_ai_model_download();

    // Launches an async native Windows Media Foundation video frame extraction job (Rule R-08).
    bool start_video_import(std::string group_id,
                            std::filesystem::path video_path,
                            std::filesystem::path output_dir,
                            VideoImportOptions options = {},
                            bool replace_existing_photos = false);

    void request_cancel() noexcept;
    void cancel_and_join();

    // Polls for completion on the UI thread; joins worker and returns result once finished.
    [[nodiscard]] std::optional<observe::sfm::SfmResult> take_finished_result();
    [[nodiscard]] std::optional<observe::sfm::MvsDenseResult> take_finished_mvs_result();
    [[nodiscard]] std::optional<observe::sfm::MeshReconstructResult> take_finished_mesh_result();
    [[nodiscard]] std::optional<VisualStitchJobResult> take_finished_stitch_result();
    [[nodiscard]] std::optional<observe::sfm::TextureBakeResult> take_finished_texture_result();
    [[nodiscard]] std::optional<AiBatchSegmentResult> take_finished_ai_segment_result();
    [[nodiscard]] std::optional<AiDownloadJobResult> take_finished_ai_download_result();
    [[nodiscard]] std::optional<VideoImportJobResult> take_finished_video_import_result();

private:
    mutable std::mutex mtx_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::atomic<int> finished_kind_{0}; // ComputeJobKind
    std::atomic<bool> cancel_{false};

    SfmProgressSnapshot progress_;
    std::optional<observe::sfm::SfmResult> result_;
    std::optional<observe::sfm::MvsDenseResult> mvs_result_;
    std::optional<observe::sfm::MeshReconstructResult> mesh_result_;
    std::optional<VisualStitchJobResult> stitch_result_;
    std::optional<observe::sfm::TextureBakeResult> texture_result_;
    std::optional<AiBatchSegmentResult> ai_segment_result_;
    std::optional<AiDownloadJobResult> ai_download_result_;
    std::optional<VideoImportJobResult> video_import_result_;
};

} // namespace observe::app

#pragma once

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
    TextureBake = 5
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

    void request_cancel() noexcept;
    void cancel_and_join();

    // Polls for completion on the UI thread; joins worker and returns result once finished.
    [[nodiscard]] std::optional<observe::sfm::SfmResult> take_finished_result();
    [[nodiscard]] std::optional<observe::sfm::MvsDenseResult> take_finished_mvs_result();
    [[nodiscard]] std::optional<observe::sfm::MeshReconstructResult> take_finished_mesh_result();
    [[nodiscard]] std::optional<VisualStitchJobResult> take_finished_stitch_result();
    [[nodiscard]] std::optional<observe::sfm::TextureBakeResult> take_finished_texture_result();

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
};

} // namespace observe::app

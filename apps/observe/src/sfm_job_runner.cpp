#include "sfm_job_runner.hpp"

#include <utility>

namespace observe::app {

SfmJobRunner::~SfmJobRunner() {
    cancel_and_join();
}

bool SfmJobRunner::is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
}

SfmProgressSnapshot SfmJobRunner::progress() const {
    std::lock_guard<std::mutex> lk(mtx_);
    SfmProgressSnapshot snap = progress_;
    snap.running = running_.load(std::memory_order_acquire);
    return snap;
}

bool SfmJobRunner::start(observe::core::Project project_snapshot,
                         std::string group_id,
                         std::filesystem::path project_root,
                         observe::sfm::SfmOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::Sfm;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando SfM";
        progress_.detail = "Preparando fotos del grupo...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           opts = options]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::SfmResult res = observe::sfm::SfmEngine::reconstruct_group(
            proj, gid, root, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::Sfm), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_dense_mvs(observe::core::Project project_snapshot,
                                   std::string group_id,
                                   std::filesystem::path project_root,
                                   observe::sfm::MvsDenseOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::DenseMvs;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando MVS Denso";
        progress_.detail = "Preparando vistas registradas y máscaras...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::MvsDenseResult res = observe::sfm::MvsDenseEngine::reconstruct_dense_group(
            proj, gid, root, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            mvs_result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::DenseMvs), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_mesh_reconstruct(observe::core::Project project_snapshot,
                                          std::string group_id,
                                          observe::sfm::MeshReconstructOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::MeshReconstruct;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando Malla 3D";
        progress_.detail = "Preparando volumen TSDF...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::MeshReconstructResult res = observe::sfm::MeshReconstructor::reconstruct_group_mesh(
            proj, gid, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            mesh_result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::MeshReconstruct), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_instance_submesh(observe::core::Project project_snapshot,
                                          std::string group_id,
                                          std::string instance_id,
                                          observe::sfm::MeshReconstructOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::MeshReconstruct;
        progress_.fraction = 0.0f;
        progress_.stage = "Sub-Malla #" + instance_id;
        progress_.detail = "Aislando puntos 3D y máscaras del objeto...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           iid = std::move(instance_id),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::MeshReconstructResult res = observe::sfm::MeshReconstructor::extract_instance_submesh(
            proj, gid, iid, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            mesh_result_ = std::move(res);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::MeshReconstruct), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_visual_island_stitch(observe::core::Project project_snapshot,
                                              std::string group_id,
                                              std::filesystem::path project_root,
                                              std::string island_a_id,
                                              std::string island_b_id) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::IslandStitchVisual;
        progress_.fraction = 0.0f;
        progress_.stage = "Auto-Unir Islas";
        progress_.detail = "Comparando rasgos RootSIFT entre islas...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           ia = std::move(island_a_id),
                           ib = std::move(island_b_id)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::IslandStitchResult sres = observe::sfm::auto_stitch_sfm_islands_visual(
            proj, gid, root, ia, ib, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            stitch_result_ = VisualStitchJobResult{gid, ia, ib, std::move(sres)};
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::IslandStitchVisual), std::memory_order_release);
    });

    return true;
}

bool SfmJobRunner::start_texture_bake(observe::core::Project project_snapshot,
                                      std::string group_id,
                                      std::filesystem::path project_root,
                                      std::filesystem::path out_atlas_png,
                                      observe::sfm::TextureBakeOptions options) {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        mvs_result_.reset();
        mesh_result_.reset();
        stitch_result_.reset();
        texture_result_.reset();
        progress_.running = true;
        progress_.job_kind = ComputeJobKind::TextureBake;
        progress_.fraction = 0.0f;
        progress_.stage = "Iniciando Textura UV";
        progress_.detail = "Cargando fotos calibradas para proyectar sobre la malla...";
        progress_.group_id = group_id;
    }
    running_.store(true, std::memory_order_release);

    worker_ = std::thread([this,
                           proj = std::move(project_snapshot),
                           gid = std::move(group_id),
                           root = std::move(project_root),
                           out_png = std::move(out_atlas_png),
                           opts = std::move(options)]() mutable {
        auto cb = [this](const observe::sfm::SfmProgress& p) {
            std::lock_guard<std::mutex> lk(mtx_);
            progress_.fraction = p.fraction;
            progress_.stage = p.stage;
            progress_.detail = p.detail;
        };

        observe::sfm::TextureBakeResult tres = observe::sfm::MeshTextureBaker::bake_group_mesh_texture(
            proj, gid, root, out_png, opts, &cancel_, cb);

        {
            std::lock_guard<std::mutex> lk(mtx_);
            texture_result_ = std::move(tres);
            progress_.running = false;
            progress_.fraction = 1.0f;
        }
        running_.store(false, std::memory_order_release);
        finished_kind_.store(static_cast<int>(ComputeJobKind::TextureBake), std::memory_order_release);
    });

    return true;
}

void SfmJobRunner::request_cancel() noexcept {
    cancel_.store(true, std::memory_order_release);
}

void SfmJobRunner::cancel_and_join() {
    cancel_.store(true, std::memory_order_release);
    if (worker_.joinable()) {
        worker_.join();
    }
    running_.store(false, std::memory_order_release);
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    result_.reset();
    mvs_result_.reset();
    mesh_result_.reset();
    stitch_result_.reset();
    texture_result_.reset();
    progress_.running = false;
    progress_.job_kind = ComputeJobKind::None;
}

std::optional<observe::sfm::SfmResult> SfmJobRunner::take_finished_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::Sfm)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(result_);
    result_.reset();
    return out;
}

std::optional<observe::sfm::MvsDenseResult> SfmJobRunner::take_finished_mvs_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::DenseMvs)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(mvs_result_);
    mvs_result_.reset();
    return out;
}

std::optional<observe::sfm::MeshReconstructResult> SfmJobRunner::take_finished_mesh_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::MeshReconstruct)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(mesh_result_);
    mesh_result_.reset();
    return out;
}

std::optional<VisualStitchJobResult> SfmJobRunner::take_finished_stitch_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::IslandStitchVisual)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(stitch_result_);
    stitch_result_.reset();
    return out;
}

std::optional<observe::sfm::TextureBakeResult> SfmJobRunner::take_finished_texture_result() {
    if (finished_kind_.load(std::memory_order_acquire) != static_cast<int>(ComputeJobKind::TextureBake)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_kind_.store(static_cast<int>(ComputeJobKind::None), std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(texture_result_);
    texture_result_.reset();
    return out;
}

} // namespace observe::app

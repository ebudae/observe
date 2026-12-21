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
    // Join any previous finished thread before starting a new one
    if (worker_.joinable()) {
        worker_.join();
    }

    cancel_.store(false, std::memory_order_release);
    finished_.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mtx_);
        result_.reset();
        progress_.running = true;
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
        finished_.store(true, std::memory_order_release);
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
    finished_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    result_.reset();
    progress_.running = false;
}

std::optional<observe::sfm::SfmResult> SfmJobRunner::take_finished_result() {
    if (!finished_.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    if (worker_.joinable()) {
        worker_.join();
    }
    finished_.store(false, std::memory_order_release);
    std::lock_guard<std::mutex> lk(mtx_);
    auto out = std::move(result_);
    result_.reset();
    return out;
}

} // namespace observe::app

#pragma once

#include "observe/core/project.hpp"
#include "observe/sfm/sfm_engine.hpp"

#include <atomic>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace observe::app {

struct SfmProgressSnapshot {
    bool running = false;
    float fraction = 0.0f;
    std::string stage;
    std::string detail;
    std::string group_id;
};

// Runs observe::sfm::SfmEngine on a background worker thread so the UI never freezes (Rule R-08).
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

    void request_cancel() noexcept;
    void cancel_and_join();

    // Polls for completion on the UI thread; joins worker and returns result once finished.
    [[nodiscard]] std::optional<observe::sfm::SfmResult> take_finished_result();

private:
    mutable std::mutex mtx_;
    std::thread worker_;
    std::atomic<bool> running_{false};
    std::atomic<bool> finished_{false};
    std::atomic<bool> cancel_{false};

    SfmProgressSnapshot progress_;
    std::optional<observe::sfm::SfmResult> result_;
};

} // namespace observe::app

#pragma once

#include "observe/core/project.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace observe::app {

enum class PataskConnState {
    Disconnected,
    Pairing,
    Connected,
    Error
};

struct PataskActivityItem {
    std::int64_t timestamp_ms = 0;
    std::string action;
    bool ok = true;
    std::string summary;
};

struct PataskBridgeSnapshot {
    PataskConnState state = PataskConnState::Disconnected;
    std::string status_text = "Desconectado";
    std::string user_code;
    std::string verify_url;
    std::string api_base_url = "https://api.patask.app";
    std::string frontend_url = "https://patask.app";
    std::string control_mode = "assisted"; // suggest | assisted | autonomous
    std::size_t pending_suggestions = 0;
    std::vector<PataskActivityItem> recent_activity;
    bool sdk_enabled = false;
};

// Thread-safe host controller wrapping the official PaTask Bridge C++17 SDK (patask::core::Client).
// Handles background pairing/long-polling, Windows DPAPI token encryption, incoming command dispatch
// on the main UI thread (respecting Observe Rule R-03), and non-blocking artifact uploads.
class ObservePataskBridge {
public:
    ObservePataskBridge();
    ~ObservePataskBridge();

    ObservePataskBridge(const ObservePataskBridge&) = delete;
    ObservePataskBridge& operator=(const ObservePataskBridge&) = delete;

    void start();
    void stop();

    void start_pairing();
    void cancel_pairing();
    void disconnect();

    void set_api_base_url(const std::string& url);
    void set_control_mode(const std::string& mode); // "suggest" | "assisted" | "autonomous"

    // Updates live Observe context & metrics sent to PaTask Project Brain on /poll heartbeats.
    void update_scene_telemetry(const observe::core::Project& project,
                                std::size_t active_group_idx,
                                double blur_threshold);

    // Optional callbacks invoked safely on the UI thread when PaTask requests pipeline/project actions.
    struct ActionCallbacks {
        std::function<bool(const std::string& project_name, const std::string& group_name)> project_new;
        std::function<int(const std::string& folder_path)> import_folder;
        std::function<bool(bool additive)> run_sfm;
        std::function<bool(int quality_preset)> run_mvs; // 0=fast, 1=high, 2=ultra
        std::function<bool(int grid_resolution, int taubin_iterations)> run_mesh;
        std::function<bool(int atlas_size)> run_texture; // 1024 | 2048 | 4096
        std::function<bool(int target_triangles)> decimate_mesh;
        std::function<bool(bool vehicles_as_intermittent)> auto_segment_group;
        std::function<bool(const std::string& instance_id)> extract_instance;
        std::function<bool(const std::string& out_path)> export_mesh;
    };
    void set_sfm_trigger_callback(std::function<bool(bool additive)> cb);
    void set_action_callbacks(ActionCallbacks cbs);

    // Executes any remote PaTask commands safely on the UI thread (call once per frame).
    void pump_main_thread_commands(observe::core::Project& project,
                                   std::size_t active_group_idx,
                                   double blur_threshold,
                                   const std::function<void(const std::string&)>& log_fn,
                                   bool& out_scene_mutated);

    // Suggest-mode staged proposal controls (call on UI thread).
    int apply_pending_suggestions(observe::core::Project& project,
                                  std::size_t active_group_idx,
                                  double blur_threshold,
                                  const std::function<void(const std::string&)>& log_fn,
                                  bool& out_scene_mutated);
    void dismiss_pending_suggestions();

    // Queues an async upload of the current .observe.json snapshot to the linked PaTask project.
    bool upload_project_snapshot_async(const observe::core::Project& project);

    [[nodiscard]] PataskBridgeSnapshot snapshot() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace observe::app

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace observe::app {

[[nodiscard]] std::optional<std::filesystem::path> open_project_dialog();
[[nodiscard]] std::optional<std::filesystem::path> save_project_dialog(const std::string& default_filename = "proyecto.observe.json");
[[nodiscard]] std::vector<std::filesystem::path> open_photos_dialog();
[[nodiscard]] std::optional<std::filesystem::path> open_video_file_dialog();
[[nodiscard]] std::optional<std::filesystem::path> open_folder_dialog();
[[nodiscard]] std::optional<std::filesystem::path> open_model_dialog();
[[nodiscard]] std::optional<std::filesystem::path> save_point_cloud_ply_dialog(const std::string& default_filename = "nube_observe.ply");
[[nodiscard]] std::optional<std::filesystem::path> save_mesh_dialog(const std::string& default_filename = "malla_observe.ply");

} // namespace observe::app

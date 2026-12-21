#pragma once

#include "observe/core/project.hpp"

#include <filesystem>
#include <optional>
#include <string>

namespace observe::core {

[[nodiscard]] std::string serialize_project_to_json(const Project& project);

[[nodiscard]] std::optional<Project> deserialize_project_from_json(const std::string& json_text,
                                                                   std::string* error_out = nullptr);

bool save_project_file(const Project& project,
                       const std::filesystem::path& file_path,
                       std::string* error_out = nullptr);

[[nodiscard]] std::optional<Project> load_project_file(const std::filesystem::path& file_path,
                                                       std::string* error_out = nullptr);

} // namespace observe::core

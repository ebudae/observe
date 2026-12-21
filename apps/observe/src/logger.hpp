#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace observe::app {

enum class LogLevel {
    Info,
    Warn,
    Error,
    Crash
};

// Initializes persistent log file (observe.log) and installs Windows crash/assert hooks.
void init_logging(const std::filesystem::path& log_file_path);
void shutdown_logging();

void log_message(LogLevel level, std::string_view message);
[[nodiscard]] std::filesystem::path current_log_file_path();

} // namespace observe::app

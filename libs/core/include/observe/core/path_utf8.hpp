#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace observe::core {

// Cross-platform C++20 UTF-8 <-> std::filesystem::path helpers.
// Prevents Windows ACP/CP1252 corruption and std::system_error on accented/Unicode paths.
[[nodiscard]] inline std::filesystem::path path_from_utf8(std::string_view utf8) {
    if (utf8.empty()) return {};
    std::u8string u8(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size());
    return std::filesystem::path(std::move(u8));
}

[[nodiscard]] inline std::string path_to_utf8(const std::filesystem::path& p) {
    const std::u8string u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

} // namespace observe::core

#pragma once

#include "observe/core/types.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace observe::core {

struct ExifMetadata {
    bool found = false;
    std::string make;
    std::string model;
    double focal_length_mm = 0.0;
    double focal_length_35mm_eq = 0.0;
    int orientation = 1;

    [[nodiscard]] std::string display_camera_name() const;
    [[nodiscard]] CameraIntrinsics estimate_intrinsics(int image_width, int image_height) const noexcept;
};

// Lightweight zero-dependency JPEG APP1/TIFF EXIF parser (supports Little-Endian II and Big-Endian MM).
[[nodiscard]] ExifMetadata parse_jpeg_exif_bytes(const std::uint8_t* data, std::size_t size);
[[nodiscard]] ExifMetadata read_jpeg_exif_file(const std::filesystem::path& file_path);

} // namespace observe::core

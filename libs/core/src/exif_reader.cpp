#include "observe/core/exif_reader.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <vector>

namespace observe::core {

namespace {

std::uint16_t read_u16(const std::uint8_t* p, bool le) {
    if (le) return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
    return static_cast<std::uint16_t>((static_cast<std::uint16_t>(p[0]) << 8) | p[1]);
}

std::uint32_t read_u32(const std::uint8_t* p, bool le) {
    if (le) {
        return static_cast<std::uint32_t>(p[0]) |
               (static_cast<std::uint32_t>(p[1]) << 8) |
               (static_cast<std::uint32_t>(p[2]) << 16) |
               (static_cast<std::uint32_t>(p[3]) << 24);
    }
    return (static_cast<std::uint32_t>(p[0]) << 24) |
           (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) |
           static_cast<std::uint32_t>(p[3]);
}

std::string trim_ascii(std::string s) {
    while (!s.empty() && (s.back() == '\0' || s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.pop_back();
    }
    std::size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) ++start;
    return s.substr(start);
}

std::string read_ascii_tag(const std::uint8_t* tiff, std::size_t tiff_len,
                           std::uint32_t count, const std::uint8_t* value_field, bool le) {
    if (count == 0) return {};
    const std::size_t capped = std::min<std::size_t>(count, 128u);
    if (count <= 4) {
        return trim_ascii(std::string(reinterpret_cast<const char*>(value_field), capped));
    }
    const std::size_t offset = static_cast<std::size_t>(read_u32(value_field, le));
    if (offset > tiff_len || capped > tiff_len - offset) return {};
    return trim_ascii(std::string(reinterpret_cast<const char*>(tiff + offset), capped));
}

double read_rational_tag(const std::uint8_t* tiff, std::size_t tiff_len,
                         const std::uint8_t* value_field, bool le) {
    const std::size_t offset = static_cast<std::size_t>(read_u32(value_field, le));
    if (offset > tiff_len || 8u > tiff_len - offset) return 0.0;
    const std::uint32_t num = read_u32(tiff + offset, le);
    const std::uint32_t den = read_u32(tiff + offset + 4, le);
    if (den == 0) return 0.0;
    return static_cast<double>(num) / static_cast<double>(den);
}

void parse_ifd(const std::uint8_t* tiff, std::size_t tiff_len,
               std::uint32_t ifd_offset, bool le,
               ExifMetadata& out, std::uint32_t* exif_subifd_offset_out) {
    const std::size_t base = static_cast<std::size_t>(ifd_offset);
    if (base > tiff_len || 2u > tiff_len - base) return;
    const std::uint16_t num_entries = read_u16(tiff + base, le);
    std::size_t pos = base + 2u;

    for (std::uint16_t i = 0; i < num_entries; ++i) {
        if (pos > tiff_len || 12u > tiff_len - pos) break;
        const std::uint16_t tag = read_u16(tiff + pos, le);
        const std::uint16_t type = read_u16(tiff + pos + 2, le);
        const std::uint32_t count = read_u32(tiff + pos + 4, le);
        const std::uint8_t* val_ptr = tiff + pos + 8;

        if (tag == 0x010F && type == 2) {
            out.make = read_ascii_tag(tiff, tiff_len, count, val_ptr, le);
        } else if (tag == 0x0110 && type == 2) {
            out.model = read_ascii_tag(tiff, tiff_len, count, val_ptr, le);
        } else if (tag == 0x0112 && type == 3) {
            out.orientation = static_cast<int>(read_u16(val_ptr, le));
        } else if (tag == 0x8769 && type == 4 && exif_subifd_offset_out) {
            *exif_subifd_offset_out = read_u32(val_ptr, le);
        } else if (tag == 0x920A && (type == 5 || type == 10)) {
            out.focal_length_mm = read_rational_tag(tiff, tiff_len, val_ptr, le);
        } else if (tag == 0xA405 && type == 3) {
            out.focal_length_35mm_eq = static_cast<double>(read_u16(val_ptr, le));
        }

        pos += 12;
    }
}

} // namespace

std::string ExifMetadata::display_camera_name() const {
    if (!model.empty()) {
        if (!make.empty() && model.find(make) == std::string::npos) {
            return make + " " + model;
        }
        return model;
    }
    if (!make.empty()) return make;
    return "Camara auto-calibrada";
}

CameraIntrinsics ExifMetadata::estimate_intrinsics(int image_width, int image_height) const noexcept {
    CameraIntrinsics intr;
    const int w = image_width > 0 ? image_width : 1920;
    const int h = image_height > 0 ? image_height : 1080;
    intr.cx = static_cast<double>(w) * 0.5;
    intr.cy = static_cast<double>(h) * 0.5;

    // Reference 35mm full-frame width is 36.0 mm.
    // Most modern phone main cameras are ~24-28mm eq. if EXIF is absent.
    double focal_35 = focal_length_35mm_eq;
    if (focal_35 <= 1.0) {
        if (focal_length_mm >= 12.0 && focal_length_mm <= 400.0) {
            focal_35 = focal_length_mm; // Likely DSLR/mirrorless lens focal length
        } else {
            focal_35 = 26.0; // Typical phone main lens default (refined later by self-calibration)
        }
    }

    const double max_dim = static_cast<double>(std::max(w, h));
    intr.focal_length_px = (focal_35 / 36.0) * max_dim;
    intr.fov_y_deg = glm::degrees(2.0 * std::atan(static_cast<double>(h) / (2.0 * intr.focal_length_px)));
    return intr;
}

ExifMetadata parse_jpeg_exif_bytes(const std::uint8_t* data, std::size_t size) {
    ExifMetadata meta;
    if (!data || size < 16) return meta;

    // Must start with JPEG SOI marker (0xFF 0xD8)
    if (data[0] != 0xFF || data[1] != 0xD8) return meta;

    std::size_t pos = 2;
    while (pos + 4 <= size) {
        if (data[pos] != 0xFF) break;
        while (pos < size && data[pos] == 0xFF) ++pos;
        if (pos >= size) break;

        const std::uint8_t marker = data[pos++];
        if (marker == 0xD9 || marker == 0xDA) break; // EOI or SOS (image data starts)

        if (pos + 2 > size) break;
        const std::uint16_t seg_len = read_u16(data + pos, false);
        if (seg_len < 2 || pos + seg_len > size) break;

        if (marker == 0xE1 && seg_len >= 16) {
            const std::uint8_t* seg = data + pos + 2;
            const std::size_t seg_data_len = seg_len - 2;
            if (std::memcmp(seg, "Exif\0\0", 6) == 0 && seg_data_len >= 14) {
                const std::uint8_t* tiff = seg + 6;
                const std::size_t tiff_len = seg_data_len - 6;

                bool le = false;
                if (tiff[0] == 'I' && tiff[1] == 'I') le = true;
                else if (tiff[0] == 'M' && tiff[1] == 'M') le = false;
                else break;

                if (read_u16(tiff + 2, le) != 42) break;
                const std::uint32_t ifd0_offset = read_u32(tiff + 4, le);

                meta.found = true;
                std::uint32_t exif_subifd = 0;
                parse_ifd(tiff, tiff_len, ifd0_offset, le, meta, &exif_subifd);
                if (exif_subifd > 0 && exif_subifd < tiff_len) {
                    parse_ifd(tiff, tiff_len, exif_subifd, le, meta, nullptr);
                }
                return meta;
            }
        }

        pos += seg_len;
    }

    return meta;
}

ExifMetadata read_jpeg_exif_file(const std::filesystem::path& file_path) {
    std::ifstream ifs(file_path, std::ios::binary);
    if (!ifs.is_open()) return {};

    // Read up to first 256 KB (EXIF APP1 is always near the start of JPEG files)
    constexpr std::size_t kMaxRead = 262144;
    std::vector<std::uint8_t> buf(kMaxRead);
    ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const auto bytes_read = static_cast<std::size_t>(ifs.gcount());
    return parse_jpeg_exif_bytes(buf.data(), bytes_read);
}

double compute_laplacian_variance(const std::uint8_t* gray, int width, int height) noexcept {
    if (!gray || width < 3 || height < 3) return -1.0;

    const std::size_t count = static_cast<std::size_t>(width - 2) * static_cast<std::size_t>(height - 2);
    double sum = 0.0;
    double sum_sq = 0.0;

    for (int y = 1; y < height - 1; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * width;
        for (int x = 1; x < width - 1; ++x) {
            const double center = static_cast<double>(gray[row + x]);
            const double lap =
                static_cast<double>(gray[row - width + x]) +
                static_cast<double>(gray[row + width + x]) +
                static_cast<double>(gray[row + x - 1]) +
                static_cast<double>(gray[row + x + 1]) -
                4.0 * center;
            sum += lap;
            sum_sq += lap * lap;
        }
    }

    const double mean = sum / static_cast<double>(count);
    const double var = (sum_sq / static_cast<double>(count)) - (mean * mean);
    return var > 0.0 ? var : 0.0;
}

} // namespace observe::core

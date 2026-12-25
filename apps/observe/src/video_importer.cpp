#include "video_importer.hpp"

#include "observe/core/path_utf8.hpp"

#include <stb_image_write.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#endif

namespace observe::app {

namespace {

inline bool is_cancelled(const std::atomic<bool>* flag) noexcept {
    return flag != nullptr && flag->load(std::memory_order_acquire);
}

#ifdef _WIN32

template <typename T>
struct ComPtr {
    T* ptr = nullptr;
    ~ComPtr() { reset(); }
    ComPtr() = default;
    ComPtr(const ComPtr&) = delete;
    ComPtr& operator=(const ComPtr&) = delete;

    void reset() {
        if (ptr) {
            ptr->Release();
            ptr = nullptr;
        }
    }
    T** put() {
        reset();
        return &ptr;
    }
    T* operator->() const { return ptr; }
    explicit operator bool() const { return ptr != nullptr; }
};

struct MfScopeGuard {
    bool co_init = false;
    bool mf_init = false;
    ~MfScopeGuard() {
        if (mf_init) MFShutdown();
        if (co_init) CoUninitialize();
    }
};

bool init_mf_scope(MfScopeGuard& guard, std::string& err_out) {
    const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_MULTITHREADED | COINIT_DISABLE_OLE1DDE);
    // RPC_E_CHANGED_MODE is fine if thread already initialized COM in another apartment
    guard.co_init = SUCCEEDED(hr_co);
    const HRESULT hr_mf = MFStartup(MF_VERSION, MFSTARTUP_LITE);
    if (FAILED(hr_mf)) {
        if (guard.co_init) {
            CoUninitialize();
            guard.co_init = false;
        }
        err_out = "No se pudo inicializar Windows Media Foundation.";
        return false;
    }
    guard.mf_init = true;
    return true;
}

bool create_video_reader(const std::filesystem::path& video_path,
                         bool enable_hw_transforms,
                         const GUID& subtype,
                         ComPtr<IMFSourceReader>& out_reader) {
    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(attrs.put(), 3))) return false;
    attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);
    if (enable_hw_transforms) {
        attrs->SetUINT32(MF_READWRITE_ENABLE_HARDWARE_TRANSFORMS, TRUE);
    }

    ComPtr<IMFSourceReader> reader;
    const std::wstring wpath = video_path.wstring();
    if (FAILED(MFCreateSourceReaderFromURL(wpath.c_str(), attrs.ptr, reader.put())) || !reader) {
        return false;
    }

    reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE);
    if (FAILED(reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), TRUE))) {
        return false;
    }

    ComPtr<IMFMediaType> out_type;
    if (FAILED(MFCreateMediaType(out_type.put()))) return false;
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    out_type->SetGUID(MF_MT_SUBTYPE, subtype);
    if (FAILED(reader->SetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                           nullptr, out_type.ptr))) {
        return false;
    }

    out_reader.reset();
    out_reader.ptr = reader.ptr;
    reader.ptr = nullptr;
    return true;
}

double compute_yplane_patch_laplacian_var(const std::uint8_t* y_plane,
                                          int stride_bytes,
                                          int ox,
                                          int oy,
                                          int cw,
                                          int ch) noexcept {
    if (cw < 8 || ch < 8) return 0.0;
    double sum = 0.0;
    double sum_sq = 0.0;
    std::size_t n = 0;
    for (int y = 1; y + 1 < ch; ++y) {
        const std::uint8_t* r_up  = y_plane + static_cast<std::size_t>(oy + y - 1) * static_cast<std::size_t>(stride_bytes) + ox;
        const std::uint8_t* r_mid = y_plane + static_cast<std::size_t>(oy + y)     * static_cast<std::size_t>(stride_bytes) + ox;
        const std::uint8_t* r_dn  = y_plane + static_cast<std::size_t>(oy + y + 1) * static_cast<std::size_t>(stride_bytes) + ox;
        for (int x = 1; x + 1 < cw; ++x) {
            const double lap = 4.0 * static_cast<double>(r_mid[x])
                             - static_cast<double>(r_mid[x - 1])
                             - static_cast<double>(r_mid[x + 1])
                             - static_cast<double>(r_up[x])
                             - static_cast<double>(r_dn[x]);
            sum += lap;
            sum_sq += lap * lap;
            ++n;
        }
    }
    if (n == 0) return 0.0;
    const double mean = sum / static_cast<double>(n);
    return std::max(0.0, (sum_sq / static_cast<double>(n)) - mean * mean);
}

// Zero-copy 5-zone sharpness directly on native NV12 8-bit luminance Y-plane (~10x faster than RGB32!).
double compute_nv12_sharpness_5zone(const std::uint8_t* y_plane,
                                    int width,
                                    int height,
                                    int stride_bytes) noexcept {
    if (!y_plane || width < 16 || height < 16) return 0.0;
    const int pw = std::clamp(width / 5, 64, 192);
    const int ph = std::clamp(height / 5, 64, 192);
    if (pw > width || ph > height) {
        return compute_yplane_patch_laplacian_var(y_plane, stride_bytes, 0, 0, width, height);
    }
    const int cx = (width - pw) / 2;
    const int cy = (height - ph) / 2;
    const int lx = std::clamp(width / 6 - pw / 2, 0, width - pw);
    const int rx = std::clamp((width * 5) / 6 - pw / 2, 0, width - pw);
    const int ty = std::clamp(height / 6 - ph / 2, 0, height - ph);
    const int by = std::clamp((height * 5) / 6 - ph / 2, 0, height - ph);
    const std::array<std::pair<int, int>, 5> origins = {{{cx, cy}, {lx, ty}, {rx, ty}, {lx, by}, {rx, by}}};
    double acc = 0.0;
    double best_zone = 0.0;
    for (const auto& [ox, oy] : origins) {
        const double v = compute_yplane_patch_laplacian_var(y_plane, stride_bytes, ox, oy, pw, ph);
        acc += v;
        if (v > best_zone) best_zone = v;
    }
    return 0.65 * (acc / 5.0) + 0.35 * best_zone;
}

void convert_nv12_to_rgb_oriented(const std::uint8_t* base,
                                  int width,
                                  int height,
                                  int stride_bytes,
                                  int uv_offset_rows,
                                  UINT32 rotation_deg,
                                  std::vector<std::uint8_t>& out_rgb,
                                  int& out_w,
                                  int& out_h) {
    const bool swap_wh = (rotation_deg == 90u || rotation_deg == 270u);
    out_w = swap_wh ? height : width;
    out_h = swap_wh ? width : height;
    out_rgb.resize(static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h) * 3u);
    const std::uint8_t* uv_base = base + static_cast<std::size_t>(uv_offset_rows) * static_cast<std::size_t>(stride_bytes);

    for (int y = 0; y < height; ++y) {
        const std::uint8_t* y_row = base + static_cast<std::size_t>(y) * static_cast<std::size_t>(stride_bytes);
        const std::uint8_t* uv_row = uv_base + static_cast<std::size_t>(y >> 1) * static_cast<std::size_t>(stride_bytes);
        for (int x = 0; x < width; ++x) {
            const int Y = static_cast<int>(y_row[x]) - 16;
            const int uv_i = (x & ~1);
            const int U = static_cast<int>(uv_row[uv_i + 0]) - 128;
            const int V = static_cast<int>(uv_row[uv_i + 1]) - 128;
            // BT.709 / studio-swing YUV -> RGB integer math
            const int c = 298 * std::max(0, Y);
            const int r = std::clamp((c + 459 * V + 128) >> 8, 0, 255);
            const int g = std::clamp((c - 55 * U - 136 * V + 128) >> 8, 0, 255);
            const int b = std::clamp((c + 541 * U + 128) >> 8, 0, 255);

            int dx = x;
            int dy = y;
            if (rotation_deg == 90u) { dx = height - 1 - y; dy = x; }
            else if (rotation_deg == 180u) { dx = width - 1 - x; dy = height - 1 - y; }
            else if (rotation_deg == 270u) { dx = y; dy = width - 1 - x; }
            const std::size_t di = (static_cast<std::size_t>(dy) * static_cast<std::size_t>(out_w) +
                                    static_cast<std::size_t>(dx)) * 3u;
            out_rgb[di + 0] = static_cast<std::uint8_t>(r);
            out_rgb[di + 1] = static_cast<std::uint8_t>(g);
            out_rgb[di + 2] = static_cast<std::uint8_t>(b);
        }
    }
}

double compute_patch_laplacian_var(const std::uint8_t* base,
                                   int height,
                                   int stride_bytes,
                                   bool bottom_up,
                                   int ox,
                                   int oy,
                                   int cw,
                                   int ch,
                                   std::vector<std::uint8_t>& gray_scratch) {
    if (cw < 8 || ch < 8) return 0.0;
    gray_scratch.resize(static_cast<std::size_t>(cw) * static_cast<std::size_t>(ch));
    for (int y = 0; y < ch; ++y) {
        const int src_y = bottom_up ? (height - 1 - (oy + y)) : (oy + y);
        const std::uint8_t* row = base + static_cast<std::size_t>(src_y) * static_cast<std::size_t>(stride_bytes);
        std::uint8_t* dst = gray_scratch.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(cw);
        for (int x = 0; x < cw; ++x) {
            const std::size_t si = static_cast<std::size_t>(ox + x) * 4u;
            // MFVideoFormat_RGB32 memory layout on little-endian Windows is B, G, R, X
            const int b = row[si + 0];
            const int g = row[si + 1];
            const int r = row[si + 2];
            dst[x] = static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
        }
    }

    double sum = 0.0;
    double sum_sq = 0.0;
    std::size_t n = 0;
    for (int y = 1; y + 1 < ch; ++y) {
        const std::uint8_t* r_up = gray_scratch.data() + static_cast<std::size_t>(y - 1) * static_cast<std::size_t>(cw);
        const std::uint8_t* r_mid = gray_scratch.data() + static_cast<std::size_t>(y) * static_cast<std::size_t>(cw);
        const std::uint8_t* r_dn = gray_scratch.data() + static_cast<std::size_t>(y + 1) * static_cast<std::size_t>(cw);
        for (int x = 1; x + 1 < cw; ++x) {
            const double lap = 4.0 * static_cast<double>(r_mid[x])
                             - static_cast<double>(r_mid[x - 1])
                             - static_cast<double>(r_mid[x + 1])
                             - static_cast<double>(r_up[x])
                             - static_cast<double>(r_dn[x]);
            sum += lap;
            sum_sq += lap * lap;
            ++n;
        }
    }
    if (n == 0) return 0.0;
    const double mean = sum / static_cast<double>(n);
    return std::max(0.0, (sum_sq / static_cast<double>(n)) - mean * mean);
}

// Evaluates native 1:1 Laplacian variance across 5 zones (center + 4 quadrants) so flat center surfaces
// (e.g. desk mats or walls) never fool anti-motion-blur frame selection.
double compute_bgra_sharpness_5zone(const std::uint8_t* base,
                                    int width,
                                    int height,
                                    int stride_bytes,
                                    bool bottom_up,
                                    std::vector<std::uint8_t>& gray_scratch) {
    if (!base || width < 16 || height < 16) return 0.0;
    const int pw = std::clamp(width / 5, 64, 192);
    const int ph = std::clamp(height / 5, 64, 192);
    if (pw > width || ph > height) {
        return compute_patch_laplacian_var(base, height, stride_bytes, bottom_up, 0, 0, width, height, gray_scratch);
    }

    const int cx = (width - pw) / 2;
    const int cy = (height - ph) / 2;
    const int lx = std::clamp(width / 6 - pw / 2, 0, width - pw);
    const int rx = std::clamp((width * 5) / 6 - pw / 2, 0, width - pw);
    const int ty = std::clamp(height / 6 - ph / 2, 0, height - ph);
    const int by = std::clamp((height * 5) / 6 - ph / 2, 0, height - ph);

    const std::array<std::pair<int, int>, 5> origins = {{
        {cx, cy}, {lx, ty}, {rx, ty}, {lx, by}, {rx, by}
    }};

    double acc = 0.0;
    double best_zone = 0.0;
    for (const auto& [ox, oy] : origins) {
        const double v = compute_patch_laplacian_var(
            base, height, stride_bytes, bottom_up, ox, oy, pw, ph, gray_scratch);
        acc += v;
        if (v > best_zone) best_zone = v;
    }
    // Blend mean across all 5 zones with strongest textured zone so both global focus and local edges count
    return 0.65 * (acc / 5.0) + 0.35 * best_zone;
}

void convert_bgra_to_rgb_oriented(const std::uint8_t* base,
                                  int width,
                                  int height,
                                  int stride_bytes,
                                  bool bottom_up,
                                  UINT32 rotation_deg,
                                  std::vector<std::uint8_t>& out_rgb,
                                  int& out_w,
                                  int& out_h) {
    const bool swap_wh = (rotation_deg == 90u || rotation_deg == 270u);
    out_w = swap_wh ? height : width;
    out_h = swap_wh ? width : height;
    out_rgb.resize(static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h) * 3u);

    for (int y = 0; y < height; ++y) {
        const int src_y = bottom_up ? (height - 1 - y) : y;
        const std::uint8_t* row = base + static_cast<std::size_t>(src_y) * static_cast<std::size_t>(stride_bytes);
        for (int x = 0; x < width; ++x) {
            const std::size_t si = static_cast<std::size_t>(x) * 4u;
            const std::uint8_t b = row[si + 0];
            const std::uint8_t g = row[si + 1];
            const std::uint8_t r = row[si + 2];

            int dx = x;
            int dy = y;
            if (rotation_deg == 90u) {
                dx = height - 1 - y;
                dy = x;
            } else if (rotation_deg == 180u) {
                dx = width - 1 - x;
                dy = height - 1 - y;
            } else if (rotation_deg == 270u) {
                dx = y;
                dy = width - 1 - x;
            }
            const std::size_t di = (static_cast<std::size_t>(dy) * static_cast<std::size_t>(out_w) +
                                    static_cast<std::size_t>(dx)) * 3u;
            out_rgb[di + 0] = r;
            out_rgb[di + 1] = g;
            out_rgb[di + 2] = b;
        }
    }
}

void stbi_write_vec_callback(void* ctx, void* data, int size) {
    auto* buf = static_cast<std::vector<std::uint8_t>*>(ctx);
    if (!buf || !data || size <= 0) return;
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    buf->insert(buf->end(), bytes, bytes + size);
}

bool write_rgb_jpeg_file(const std::filesystem::path& path,
                         int width,
                         int height,
                         const std::vector<std::uint8_t>& rgb,
                         int quality) {
    if (width <= 0 || height <= 0 || rgb.empty()) return false;
    std::vector<std::uint8_t> jpg;
    jpg.reserve(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) / 3u);
    const int q = std::clamp(quality, 60, 100);
    if (!stbi_write_jpg_to_func(stbi_write_vec_callback, &jpg, width, height, 3, rgb.data(), q)) {
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(jpg.data()), static_cast<std::streamsize>(jpg.size()));
    return ofs.good();
}

void query_video_stream_info(IMFSourceReader* reader,
                             UINT32& frame_w,
                             UINT32& frame_h,
                             UINT32& rotation_deg,
                             LONGLONG& duration_100ns,
                             double& approx_fps) {
    frame_w = 0;
    frame_h = 0;
    rotation_deg = 0;
    duration_100ns = 0;
    approx_fps = 30.0;

    ComPtr<IMFMediaType> native_type;
    if (SUCCEEDED(reader->GetNativeMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                             0, native_type.put())) && native_type) {
        MFGetAttributeSize(native_type.ptr, MF_MT_FRAME_SIZE, &frame_w, &frame_h);
        native_type->GetUINT32(MF_MT_VIDEO_ROTATION, &rotation_deg);
        UINT32 fps_num = 0, fps_den = 0;
        if (SUCCEEDED(MFGetAttributeRatio(native_type.ptr, MF_MT_FRAME_RATE, &fps_num, &fps_den)) &&
            fps_num > 0 && fps_den > 0) {
            approx_fps = static_cast<double>(fps_num) / static_cast<double>(fps_den);
        }
    }
    if (rotation_deg != 90u && rotation_deg != 180u && rotation_deg != 270u) {
        rotation_deg = 0u;
    }

    PROPVARIANT var_dur;
    PropVariantInit(&var_dur);
    if (SUCCEEDED(reader->GetPresentationAttribute(static_cast<DWORD>(MF_SOURCE_READER_MEDIASOURCE),
                                                   MF_PD_DURATION, &var_dur))) {
        if (var_dur.vt == VT_UI8) {
            duration_100ns = static_cast<LONGLONG>(var_dur.uhVal.QuadPart);
        } else if (var_dur.vt == VT_I8) {
            duration_100ns = var_dur.hVal.QuadPart;
        }
        PropVariantClear(&var_dur);
    }
}

#endif // _WIN32

} // namespace

VideoMetadata probe_video_metadata(const std::filesystem::path& video_path) {
    VideoMetadata meta;
#ifndef _WIN32
    (void)video_path;
    meta.error = "Requiere Windows Media Foundation.";
    return meta;
#else
    std::error_code ec;
    if (video_path.empty() || !std::filesystem::exists(video_path, ec) || ec) {
        meta.error = "El archivo de video no existe.";
        return meta;
    }

    MfScopeGuard guard;
    if (!init_mf_scope(guard, meta.error)) return meta;

    ComPtr<IMFSourceReader> reader;
    const std::wstring wpath = video_path.wstring();
    if (FAILED(MFCreateSourceReaderFromURL(wpath.c_str(), nullptr, reader.put())) || !reader) {
        meta.error = "No se pudo abrir el video con Media Foundation.";
        return meta;
    }

    UINT32 frame_w = 0, frame_h = 0, rotation_deg = 0;
    LONGLONG duration_100ns = 0;
    double approx_fps = 30.0;
    query_video_stream_info(reader.ptr, frame_w, frame_h, rotation_deg, duration_100ns, approx_fps);
    if (frame_w == 0 || frame_h == 0) {
        meta.error = "No se detecto pista de video valida.";
        return meta;
    }
    const bool swap_wh = (rotation_deg == 90u || rotation_deg == 270u);
    meta.width = swap_wh ? static_cast<int>(frame_h) : static_cast<int>(frame_w);
    meta.height = swap_wh ? static_cast<int>(frame_w) : static_cast<int>(frame_h);
    meta.duration_seconds = static_cast<double>(duration_100ns) * 1e-7;
    meta.approx_fps = approx_fps;
    meta.ok = true;
    return meta;
#endif
}

VideoImportResult extract_sharp_frames_from_video(
    const std::filesystem::path& video_path,
    const std::filesystem::path& output_dir,
    const VideoImportOptions& options,
    const std::atomic<bool>* cancel_flag,
    const std::function<void(float, const std::string&)>& progress_cb) {
    VideoImportResult result;
#ifndef _WIN32
    (void)video_path;
    (void)output_dir;
    (void)options;
    (void)cancel_flag;
    (void)progress_cb;
    result.error = "La importacion nativa de video requiere Windows Media Foundation.";
    return result;
#else
    std::error_code ec;
    if (video_path.empty() || !std::filesystem::exists(video_path, ec) || ec) {
        result.error = "El archivo de video no existe: " + observe::core::path_to_utf8(video_path);
        return result;
    }

    std::filesystem::create_directories(output_dir, ec);
    if (ec) {
        result.error = "No se pudo crear la carpeta de frames: " + observe::core::path_to_utf8(output_dir);
        return result;
    }

    const int target_frames = std::clamp(options.target_frames, 4, 600);
    const int burst_limit = std::clamp(options.burst_frames, 2, 24);

    MfScopeGuard guard;
    if (!init_mf_scope(guard, result.error)) return result;

    // Prefer native NV12 GPU hardware video decoder (2.7x less DMA + zero GPU RGB conversion + direct Y-plane sharpness!),
    // with automatic fallback to software NV12 and RGB32.
    ComPtr<IMFSourceReader> reader;
    bool is_nv12 = false;
    if (create_video_reader(video_path, true, MFVideoFormat_NV12, reader)) {
        result.used_hardware_decode = true;
        is_nv12 = true;
    } else if (create_video_reader(video_path, true, MFVideoFormat_RGB32, reader)) {
        result.used_hardware_decode = true;
        is_nv12 = false;
    } else if (create_video_reader(video_path, false, MFVideoFormat_NV12, reader)) {
        is_nv12 = true;
    } else if (!create_video_reader(video_path, false, MFVideoFormat_RGB32, reader)) {
        result.error = "No se pudo abrir o decodificar el video con Media Foundation (formato o codec no soportado; "
                       "si es H.265/HEVC instala la extension de video HEVC de Windows): " +
                       observe::core::path_to_utf8(video_path);
        return result;
    }

    ComPtr<IMFMediaType> cur_type;
    if (FAILED(reader->GetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                           cur_type.put())) || !cur_type) {
        result.error = "No se pudo consultar el formato de salida del video.";
        return result;
    }

    UINT32 frame_w = 0, frame_h = 0;
    if (FAILED(MFGetAttributeSize(cur_type.ptr, MF_MT_FRAME_SIZE, &frame_w, &frame_h)) ||
        frame_w == 0 || frame_h == 0) {
        result.error = "Dimensiones de video invalidas.";
        return result;
    }

    UINT32 default_stride_u32 = 0;
    INT32 signed_stride = is_nv12 ? static_cast<INT32>(frame_w) : static_cast<INT32>(frame_w * 4u);
    if (SUCCEEDED(cur_type->GetUINT32(MF_MT_DEFAULT_STRIDE, &default_stride_u32))) {
        signed_stride = static_cast<INT32>(default_stride_u32);
    }
    const bool default_bottom_up = (!is_nv12 && signed_stride < 0);
    const int min_stride = is_nv12 ? static_cast<int>(frame_w) : static_cast<int>(frame_w * 4u);
    const int default_stride_abs = std::max<int>(min_stride, std::abs(static_cast<int>(signed_stride)));

    UINT32 native_w = 0, native_h = 0, rotation_deg = 0;
    LONGLONG duration_100ns = 0;
    double approx_fps = 30.0;
    query_video_stream_info(reader.ptr, native_w, native_h, rotation_deg, duration_100ns, approx_fps);

    const bool swap_wh = (rotation_deg == 90u || rotation_deg == 270u);
    result.video_width = swap_wh ? static_cast<int>(frame_h) : static_cast<int>(frame_w);
    result.video_height = swap_wh ? static_cast<int>(frame_w) : static_cast<int>(frame_h);
    result.duration_seconds = static_cast<double>(duration_100ns) * 1e-7;

    const LONGLONG bucket_100ns = (duration_100ns > 0)
        ? std::max<LONGLONG>(1, duration_100ns / static_cast<LONGLONG>(target_frames))
        : 0;
    const std::size_t needed_bytes = is_nv12
        ? (static_cast<std::size_t>(default_stride_abs) * (static_cast<std::size_t>(frame_h) * 3u / 2u))
        : (static_cast<std::size_t>(default_stride_abs) * static_cast<std::size_t>(frame_h));

    std::vector<std::uint8_t> gray_scratch;
    std::vector<std::uint8_t> best_rgb;
    int best_w = 0, best_h = 0;
    double best_sharpness = -1.0;
    double sum_saved_sharpness = 0.0;
    int saved_index = 0;

    // Async parallel JPEG encoder thread overlaps disk/JPEG compression with video decoding!
    struct PendingJpeg {
        std::filesystem::path path;
        int w = 0;
        int h = 0;
        std::vector<std::uint8_t> rgb;
        int quality = 93;
    };
    std::mutex jpg_mtx;
    std::condition_variable jpg_cv;
    std::deque<PendingJpeg> jpg_q;
    bool jpg_done = false;
    std::vector<std::filesystem::path> saved_files_async;
    std::thread jpg_writer([&]() {
        for (;;) {
            PendingJpeg job;
            {
                std::unique_lock<std::mutex> lk(jpg_mtx);
                jpg_cv.wait(lk, [&]() { return !jpg_q.empty() || jpg_done; });
                if (jpg_q.empty() && jpg_done) break;
                job = std::move(jpg_q.front());
                jpg_q.pop_front();
                jpg_cv.notify_all();
            }
            if (write_rgb_jpeg_file(job.path, job.w, job.h, job.rgb, job.quality)) {
                std::lock_guard<std::mutex> lk(jpg_mtx);
                saved_files_async.push_back(std::move(job.path));
            }
        }
    });
    struct JpgThreadGuard {
        std::mutex& m;
        std::condition_variable& cv;
        bool& done;
        std::thread& th;
        ~JpgThreadGuard() {
            {
                std::lock_guard<std::mutex> lk(m);
                done = true;
            }
            cv.notify_all();
            if (th.joinable()) th.join();
        }
    } jpg_guard{jpg_mtx, jpg_cv, jpg_done, jpg_writer};

    auto eval_sample_if_sharpest = [&](IMFSample* sample) {
        if (!sample) return;
        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(buf.put())) || !buf) return;
        BYTE* data_ptr = nullptr;
        DWORD max_len = 0, cur_len = 0;
        if (FAILED(buf->Lock(&data_ptr, &max_len, &cur_len)) || !data_ptr) return;
        if (cur_len >= needed_bytes) {
            if (is_nv12) {
                const double sharp = compute_nv12_sharpness_5zone(
                    data_ptr, static_cast<int>(frame_w), static_cast<int>(frame_h), default_stride_abs);
                if (sharp > best_sharpness) {
                    best_sharpness = sharp;
                    // Some HW decoders align NV12 UV plane to 16-row height; infer exact UV offset from cur_len!
                    const int total_rows = static_cast<int>(cur_len / static_cast<std::size_t>(std::max(1, default_stride_abs)));
                    const int uv_off = (total_rows >= static_cast<int>(frame_h) * 3 / 2)
                        ? std::max<int>(static_cast<int>(frame_h), (total_rows * 2) / 3)
                        : static_cast<int>(frame_h);
                    const int uv_rows_clamped = (static_cast<std::size_t>(uv_off + static_cast<int>(frame_h) / 2) *
                                                 static_cast<std::size_t>(default_stride_abs) <= cur_len)
                        ? uv_off : static_cast<int>(frame_h);
                    convert_nv12_to_rgb_oriented(
                        data_ptr, static_cast<int>(frame_w), static_cast<int>(frame_h),
                        default_stride_abs, uv_rows_clamped, rotation_deg, best_rgb, best_w, best_h);
                }
            } else {
                const double sharp = compute_bgra_sharpness_5zone(
                    data_ptr,
                    static_cast<int>(frame_w),
                    static_cast<int>(frame_h),
                    default_stride_abs,
                    default_bottom_up,
                    gray_scratch);
                if (sharp > best_sharpness) {
                    best_sharpness = sharp;
                    convert_bgra_to_rgb_oriented(
                        data_ptr,
                        static_cast<int>(frame_w),
                        static_cast<int>(frame_h),
                        default_stride_abs,
                        default_bottom_up,
                        rotation_deg,
                        best_rgb,
                        best_w,
                        best_h);
                }
            }
        }
        buf->Unlock();
    };

    auto flush_bucket = [&]() {
        if (best_rgb.empty() || best_w <= 0 || best_h <= 0) return;
        if (best_sharpness <= 0.0 && options.min_sharpness > 0.0) {
            best_rgb.clear();
            best_sharpness = -1.0;
            return;
        }
        ++saved_index;
        std::ostringstream oss;
        oss << "frame_" << std::setw(4) << std::setfill('0') << saved_index << ".jpg";
        const std::filesystem::path out_file = output_dir / oss.str();
        sum_saved_sharpness += best_sharpness;
        {
            std::unique_lock<std::mutex> lk(jpg_mtx);
            jpg_cv.wait(lk, [&]() { return jpg_q.size() < 8u; });
            jpg_q.push_back({out_file, best_w, best_h, std::move(best_rgb), options.jpeg_quality});
        }
        jpg_cv.notify_one();
        best_rgb.clear();
        best_sharpness = -1.0;
    };

    // High-speed temporal burst mode: jumps directly to each time window via SetCurrentPosition (when > 0.65s away)
    // and evaluates only a tight `burst_limit`-frame burst around each window center!
    const bool use_fast_seek = options.fast_seek && duration_100ns > 0 && bucket_100ns >= 3500000LL; // >= 0.35s/bucket
    if (use_fast_seek) {
        result.used_fast_seek = true;
        bool seek_supported = true;
        LONGLONG last_ts = -1;
        bool hit_eof = false;
        const int eval_stride = (approx_fps > 45.0) ? 2 : 1; // At 60fps, inspect every 2nd frame for wider anti-blur span
        const LONGLONG pre_roll_100ns = std::min<LONGLONG>(bucket_100ns / 3, 1500000LL); // 0.15 s

        for (int b = 0; b < target_frames && !hit_eof; ++b) {
            if (is_cancelled(cancel_flag)) {
                result.cancelled = true;
                result.error = "Extraccion de video cancelada por el usuario.";
                return result;
            }

            const LONGLONG t_center = bucket_100ns * static_cast<LONGLONG>(b) + bucket_100ns / 2;
            const LONGLONG t_win_start = std::max<LONGLONG>(0, t_center - pre_roll_100ns);
            const LONGLONG t_win_end = std::min<LONGLONG>(duration_100ns, bucket_100ns * static_cast<LONGLONG>(b + 1));

            // Seek forward whenever next window is > 0.65s ahead (prevents decoding thousands of unused intermediate frames!)
            if (seek_supported && ((last_ts < 0 && t_win_start > 5000000LL) || (last_ts >= 0 && t_win_start > last_ts + 6500000LL))) {
                PROPVARIANT var_pos;
                PropVariantInit(&var_pos);
                var_pos.vt = VT_I8;
                var_pos.hVal.QuadPart = t_win_start;
                const HRESULT hr_seek = reader->SetCurrentPosition(GUID_NULL, var_pos);
                PropVariantClear(&var_pos);
                if (FAILED(hr_seek)) {
                    seek_supported = false;
                } else {
                    last_ts = -1;
                }
            }

            best_rgb.clear();
            best_sharpness = -1.0;
            int evaluated_in_burst = 0;
            int burst_seen = 0;
            int skipped_before_win = 0;

            for (;;) {
                if (is_cancelled(cancel_flag)) {
                    result.cancelled = true;
                    result.error = "Extraccion de video cancelada por el usuario.";
                    return result;
                }
                DWORD stream_idx = 0;
                DWORD flags = 0;
                LONGLONG ts = 0;
                ComPtr<IMFSample> sample;
                const HRESULT hr = reader->ReadSample(
                    static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                    0, &stream_idx, &flags, &ts, sample.put());
                if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) {
                    hit_eof = true;
                    break;
                }
                if (!sample) continue;

                ++result.total_frames_scanned;
                last_ts = ts;

                if (ts < t_win_start && skipped_before_win < 360) {
                    ++skipped_before_win;
                    continue;
                }

                // Evaluate this frame if within our anti-blur burst
                if ((burst_seen % eval_stride == 0) || evaluated_in_burst == 0) {
                    eval_sample_if_sharpest(sample.ptr);
                    ++evaluated_in_burst;
                }
                ++burst_seen;

                if (evaluated_in_burst >= burst_limit || ts >= t_win_end) {
                    break;
                }
            }

            flush_bucket();

            if (progress_cb) {
                const float prog = std::clamp(static_cast<float>(b + 1) / static_cast<float>(target_frames), 0.0f, 0.99f);
                progress_cb(prog, "Extrayendo video (" + std::to_string(saved_index) +
                                  "/" + std::to_string(target_frames) + " frames nitidos)...");
            }
        }
    } else {
        // Sequential full-clip scan (used for dense high-frame-count extraction or videos lacking duration metadata)
        int active_bucket = -1;
        const int fallback_bucket_frames = 10;
        const int eval_stride = (approx_fps > 45.0) ? 2 : 1;

        for (;;) {
            if (is_cancelled(cancel_flag)) {
                result.cancelled = true;
                result.error = "Extraccion de video cancelada por el usuario.";
                return result;
            }
            DWORD stream_idx = 0;
            DWORD flags = 0;
            LONGLONG timestamp_100ns = 0;
            ComPtr<IMFSample> sample;
            const HRESULT hr = reader->ReadSample(
                static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                0, &stream_idx, &flags, &timestamp_100ns, sample.put());
            if (FAILED(hr) || (flags & MF_SOURCE_READERF_ENDOFSTREAM)) {
                break;
            }
            if (!sample) continue;

            const int frame_idx = result.total_frames_scanned++;
            const int bucket = (bucket_100ns > 0)
                ? std::clamp(static_cast<int>(timestamp_100ns / bucket_100ns), 0, target_frames - 1)
                : std::min(target_frames - 1, frame_idx / fallback_bucket_frames);

            if (active_bucket >= 0 && bucket != active_bucket) {
                flush_bucket();
            }
            active_bucket = bucket;

            if (progress_cb && (frame_idx % 8 == 0)) {
                const float prog = (duration_100ns > 0)
                    ? std::clamp(static_cast<float>(timestamp_100ns) / static_cast<float>(duration_100ns), 0.0f, 0.99f)
                    : std::min(0.95f, static_cast<float>(saved_index) / static_cast<float>(target_frames));
                progress_cb(prog, "Analizando nitidez del video (" + std::to_string(saved_index) +
                                  "/" + std::to_string(target_frames) + " frames)...");
            }

            if (best_sharpness < 0.0 || (frame_idx % eval_stride == 0)) {
                eval_sample_if_sharpest(sample.ptr);
            }
        }
        flush_bucket();
    }

    // Drain async JPEG encoder thread cleanly before returning
    {
        std::lock_guard<std::mutex> lk(jpg_mtx);
        jpg_done = true;
    }
    jpg_cv.notify_all();
    if (jpg_writer.joinable()) jpg_writer.join();
    std::sort(saved_files_async.begin(), saved_files_async.end());
    result.extracted_files = std::move(saved_files_async);

    if (result.extracted_files.empty()) {
        result.error = "No se pudo extraer ningun fotograma valido del video.";
        return result;
    }

    result.avg_sharpness = sum_saved_sharpness / static_cast<double>(result.extracted_files.size());
    result.ok = true;
    if (progress_cb) {
        progress_cb(1.0f, "Extraccion de video completada.");
    }
    return result;
#endif
}

} // namespace observe::app

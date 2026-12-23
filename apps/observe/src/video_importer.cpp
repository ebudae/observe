#include "video_importer.hpp"

#include "observe/core/path_utf8.hpp"

#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <sstream>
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

double compute_bgra_sharpness(const std::uint8_t* base,
                              int width,
                              int height,
                              int stride_bytes,
                              bool bottom_up) {
    if (!base || width < 8 || height < 8) return 0.0;
    const int cw = std::min(width, 384);
    const int ch = std::min(height, 384);
    const int ox = (width - cw) / 2;
    const int oy = (height - ch) / 2;

    std::vector<std::uint8_t> gray(static_cast<std::size_t>(cw) * static_cast<std::size_t>(ch));
    for (int y = 0; y < ch; ++y) {
        const int src_y = bottom_up ? (height - 1 - (oy + y)) : (oy + y);
        const std::uint8_t* row = base + static_cast<std::size_t>(src_y) * static_cast<std::size_t>(stride_bytes);
        for (int x = 0; x < cw; ++x) {
            const std::size_t si = static_cast<std::size_t>(ox + x) * 4u;
            // MFVideoFormat_RGB32 memory layout on little-endian Windows is B, G, R, X
            const int b = row[si + 0];
            const int g = row[si + 1];
            const int r = row[si + 2];
            gray[static_cast<std::size_t>(y) * static_cast<std::size_t>(cw) + static_cast<std::size_t>(x)] =
                static_cast<std::uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
        }
    }

    double sum = 0.0;
    double sum_sq = 0.0;
    std::size_t n = 0;
    for (int y = 1; y + 1 < ch; ++y) {
        for (int x = 1; x + 1 < cw; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(cw) + static_cast<std::size_t>(x);
            const double lap = 4.0 * static_cast<double>(gray[i])
                             - static_cast<double>(gray[i - 1])
                             - static_cast<double>(gray[i + 1])
                             - static_cast<double>(gray[i - static_cast<std::size_t>(cw)])
                             - static_cast<double>(gray[i + static_cast<std::size_t>(cw)]);
            sum += lap;
            sum_sq += lap * lap;
            ++n;
        }
    }
    if (n == 0) return 0.0;
    const double mean = sum / static_cast<double>(n);
    return std::max(0.0, (sum_sq / static_cast<double>(n)) - mean * mean);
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

#endif // _WIN32

} // namespace

VideoImportResult extract_sharp_frames_from_video(
    const std::filesystem::path& video_path,
    const std::filesystem::path& output_dir,
    const VideoImportOptions& options,
    const std::function<void(float, const std::string&)>& progress_cb) {
    VideoImportResult result;
#ifndef _WIN32
    (void)video_path;
    (void)output_dir;
    (void)options;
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

    const int target_frames = std::clamp(options.target_frames, 4, 250);

    const HRESULT hr_co = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    const bool did_co_init = SUCCEEDED(hr_co);
    const HRESULT hr_mf = MFStartup(MF_VERSION, MFSTARTUP_LITE);
    if (FAILED(hr_mf)) {
        if (did_co_init) CoUninitialize();
        result.error = "No se pudo inicializar Windows Media Foundation.";
        return result;
    }

    struct MfGuard {
        bool co_init = false;
        ~MfGuard() {
            MFShutdown();
            if (co_init) CoUninitialize();
        }
    } guard{did_co_init};

    ComPtr<IMFAttributes> attrs;
    if (FAILED(MFCreateAttributes(attrs.put(), 2))) {
        result.error = "Error creando atributos de Media Foundation.";
        return result;
    }
    attrs->SetUINT32(MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING, TRUE);

    ComPtr<IMFSourceReader> reader;
    const std::wstring wpath = video_path.wstring();
    if (FAILED(MFCreateSourceReaderFromURL(wpath.c_str(), attrs.ptr, reader.put())) || !reader) {
        result.error = "No se pudo abrir el video con Media Foundation (formato o codec no soportado): " +
                       observe::core::path_to_utf8(video_path);
        return result;
    }

    // Deselect all streams except the first video stream for maximum decoding throughput
    reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_ALL_STREAMS), FALSE);
    if (FAILED(reader->SetStreamSelection(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM), TRUE))) {
        result.error = "El archivo no contiene una pista de video valida.";
        return result;
    }

    // Request RGB32 (uncompressed BGRA) output so Media Foundation handles YUV->RGB conversion
    ComPtr<IMFMediaType> out_type;
    if (FAILED(MFCreateMediaType(out_type.put()))) {
        result.error = "Error creando MediaType RGB32.";
        return result;
    }
    out_type->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
    out_type->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32);
    if (FAILED(reader->SetCurrentMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                           nullptr, out_type.ptr))) {
        result.error = "Media Foundation no pudo decodificar el video a RGB32.";
        return result;
    }

    // Query negotiated dimensions, stride and optional rotation tag (smartphone portrait videos)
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
    INT32 signed_stride = static_cast<INT32>(frame_w * 4u);
    if (SUCCEEDED(cur_type->GetUINT32(MF_MT_DEFAULT_STRIDE, &default_stride_u32))) {
        signed_stride = static_cast<INT32>(default_stride_u32);
    }
    const bool default_bottom_up = (signed_stride < 0);
    const int default_stride_abs = std::max<int>(static_cast<int>(frame_w * 4u),
                                                 std::abs(static_cast<int>(signed_stride)));

    UINT32 rotation_deg = 0;
    ComPtr<IMFMediaType> native_type;
    if (SUCCEEDED(reader->GetNativeMediaType(static_cast<DWORD>(MF_SOURCE_READER_FIRST_VIDEO_STREAM),
                                             0, native_type.put())) && native_type) {
        native_type->GetUINT32(MF_MT_VIDEO_ROTATION, &rotation_deg);
    }
    if (rotation_deg != 90u && rotation_deg != 180u && rotation_deg != 270u) {
        rotation_deg = 0u;
    }

    // Query total clip duration in 100-nanosecond ticks
    LONGLONG duration_100ns = 0;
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

    const bool swap_wh = (rotation_deg == 90u || rotation_deg == 270u);
    result.video_width = swap_wh ? static_cast<int>(frame_h) : static_cast<int>(frame_w);
    result.video_height = swap_wh ? static_cast<int>(frame_w) : static_cast<int>(frame_h);
    result.duration_seconds = static_cast<double>(duration_100ns) * 1e-7;

    // Partition video duration into `target_frames` uniform time buckets and keep ONLY the sharpest frame per bucket.
    const LONGLONG bucket_100ns = (duration_100ns > 0)
        ? std::max<LONGLONG>(1, duration_100ns / static_cast<LONGLONG>(target_frames))
        : 0;

    int active_bucket = -1;
    double best_sharpness = -1.0;
    std::vector<std::uint8_t> best_rgb;
    int best_w = 0, best_h = 0;
    double sum_saved_sharpness = 0.0;
    int saved_index = 0;

    auto flush_bucket = [&]() {
        if (best_rgb.empty() || best_w <= 0 || best_h <= 0) return;
        // Always save the sharpest frame in the bucket unless completely blank (sharpness == 0)
        if (best_sharpness <= 0.0 && options.min_sharpness > 0.0) {
            best_rgb.clear();
            best_sharpness = -1.0;
            return;
        }
        ++saved_index;
        std::ostringstream oss;
        oss << "frame_" << std::setw(4) << std::setfill('0') << saved_index << ".jpg";
        const std::filesystem::path out_file = output_dir / oss.str();
        if (write_rgb_jpeg_file(out_file, best_w, best_h, best_rgb, options.jpeg_quality)) {
            result.extracted_files.push_back(out_file);
            sum_saved_sharpness += best_sharpness;
        }
        best_rgb.clear();
        best_sharpness = -1.0;
    };

    // Fallback frame stride when container duration metadata is missing
    const int fallback_bucket_frames = 10;

    for (;;) {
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
            progress_cb(prog, "Analizando nitidez del video (" + std::to_string(result.extracted_files.size()) +
                              "/" + std::to_string(target_frames) + " frames)...");
        }

        ComPtr<IMFMediaBuffer> buf;
        if (FAILED(sample->ConvertToContiguousBuffer(buf.put())) || !buf) continue;

        BYTE* data_ptr = nullptr;
        DWORD max_len = 0, cur_len = 0;
        if (FAILED(buf->Lock(&data_ptr, &max_len, &cur_len)) || !data_ptr) continue;

        const std::size_t needed_bytes = static_cast<std::size_t>(default_stride_abs) * static_cast<std::size_t>(frame_h);
        if (cur_len >= needed_bytes) {
            const double sharp = compute_bgra_sharpness(
                data_ptr,
                static_cast<int>(frame_w),
                static_cast<int>(frame_h),
                default_stride_abs,
                default_bottom_up);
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
        buf->Unlock();
    }

    flush_bucket();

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

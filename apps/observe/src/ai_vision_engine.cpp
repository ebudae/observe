#include "ai_vision_engine.hpp"

#include "observe/core/path_utf8.hpp"

#if defined(OBSERVE_HAS_ONNXRUNTIME)
#pragma warning(push)
#pragma warning(disable : 4100 4127 4244 4267)
#include <onnxruntime_cxx_api.h>
#pragma warning(pop)
#if defined(OBSERVE_HAS_DIRECTML)
extern "C" {
ORT_API_STATUS(OrtSessionOptionsAppendExecutionProvider_DML, OrtSessionOptions* options, int device_id);
}
#endif
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <vector>

namespace observe::app {

namespace {

using namespace observe::core;

constexpr const char* kSceneModelFilename   = "upernet_convnext_tiny_ade20k.onnx";
constexpr const char* kSamEncoderFilename   = "mobile_sam_image_encoder.onnx";
constexpr const char* kSamDecoderFilename   = "sam_mask_decoder_single.onnx";
constexpr const char* kDepthModelFilename   = "depth_anything_v2_vits.onnx";

constexpr const wchar_t* kSceneModelUrl =
    L"https://huggingface.co/JElvis/upernet-convnext-tiny-ade-onnx/resolve/main/model.onnx";
constexpr const wchar_t* kSamEncoderUrl =
    L"https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx";
constexpr const wchar_t* kSamDecoderUrl =
    L"https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_single.onnx";
constexpr const wchar_t* kDepthModelUrl =
    L"https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx";

bool file_looks_valid_onnx(const std::filesystem::path& p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec) && !ec && std::filesystem::file_size(p, ec) > 1024u * 1024u;
}

// Maps canonical ADE20K 150-class index (0..149) to Observe encoded SemanticClass label (0 = unassigned).
std::uint8_t map_ade20k_class_to_observe(int ade_cls, const AiSegmentOptions& opts) noexcept {
    switch (ade_cls) {
        // Sky
        case 2: // sky
            return opts.detect_sky ? encode_semantic_label(SemanticClass::Sky) : kUnassignedLabel;

        // People
        case 12: // person
            return opts.detect_people ? encode_semantic_label(SemanticClass::Person) : kUnassignedLabel;

        // Animals (always moving/dynamic)
        case 126: // animal
            return opts.detect_vehicles ? encode_semantic_label(SemanticClass::Dynamic) : kUnassignedLabel;

        // Vehicles (cars, buses, trucks, vans, motorbikes, bicycles, boats, planes)
        case 20:  // car
        case 76:  // boat
        case 80:  // bus
        case 83:  // truck
        case 90:  // airplane
        case 102: // van
        case 103: // ship
        case 116: // minibike / motorbike
        case 127: // bicycle
            if (!opts.detect_vehicles) return kUnassignedLabel;
            return encode_semantic_label(opts.vehicles_as_intermittent
                                             ? SemanticClass::Intermittent
                                             : SemanticClass::Dynamic);

        // Vegetation / Trees
        case 4:  // tree
        case 9:  // grass
        case 17: // plant
        case 66: // flower
        case 72: // palm
            return opts.detect_trees ? encode_semantic_label(SemanticClass::Tree) : kUnassignedLabel;

        // Ground / Floor / Road
        case 3:  // floor
        case 6:  // road
        case 11: // sidewalk
        case 13: // earth
        case 28: // rug
        case 29: // field
        case 46: // sand
        case 52: // path
        case 54: // runway
        case 91: // dirt track
        case 94: // land
            return opts.detect_ground ? encode_semantic_label(SemanticClass::Ground) : kUnassignedLabel;

        // Reflective / Transparent / Water / Glass / Mirrors
        case 8:   // windowpane
        case 21:  // water
        case 26:  // sea
        case 27:  // mirror
        case 60:  // river
        case 109: // swimming pool
        case 113: // waterfall
        case 128: // lake
            return opts.detect_reflective ? encode_semantic_label(SemanticClass::Reflective) : kUnassignedLabel;

        // Rigid static architecture & furniture (optional: default leaves 0 -> Base Static)
        case 0:  // wall
        case 1:  // building
        case 5:  // ceiling
        case 15: // table
        case 25: // house
        case 33: // desk
        case 48: // skyscraper
        case 53: // stairs
        case 61: // bridge
            return opts.paint_static_background ? encode_semantic_label(SemanticClass::Static) : kUnassignedLabel;

        default:
            return opts.paint_static_background ? encode_semantic_label(SemanticClass::Static) : kUnassignedLabel;
    }
}

void tally_label_counts(AiSceneSegmentResult& res) noexcept {
    res.person_px = res.vehicle_px = res.sky_px = res.tree_px =
        res.ground_px = res.reflective_px = res.static_px = 0;
    const std::uint8_t l_per = encode_semantic_label(SemanticClass::Person);
    const std::uint8_t l_dyn = encode_semantic_label(SemanticClass::Dynamic);
    const std::uint8_t l_int = encode_semantic_label(SemanticClass::Intermittent);
    const std::uint8_t l_sky = encode_semantic_label(SemanticClass::Sky);
    const std::uint8_t l_tre = encode_semantic_label(SemanticClass::Tree);
    const std::uint8_t l_gnd = encode_semantic_label(SemanticClass::Ground);
    const std::uint8_t l_ref = encode_semantic_label(SemanticClass::Reflective);
    const std::uint8_t l_sta = encode_semantic_label(SemanticClass::Static);

    for (std::uint8_t lbl : res.labels) {
        if (lbl == l_per) ++res.person_px;
        else if (lbl == l_dyn || lbl == l_int) ++res.vehicle_px;
        else if (lbl == l_sky) ++res.sky_px;
        else if (lbl == l_tre) ++res.tree_px;
        else if (lbl == l_gnd) ++res.ground_px;
        else if (lbl == l_ref) ++res.reflective_px;
        else if (lbl == l_sta) ++res.static_px;
    }
}

// Fast offline color/texture heuristic fallback (Rule R-03: works with zero neural models).
AiSceneSegmentResult run_heuristic_scene_segment(const unsigned char* rgba,
                                                 int img_w,
                                                 int img_h,
                                                 int mask_w,
                                                 int mask_h,
                                                 const AiSegmentOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    AiSceneSegmentResult res;
    res.backend_name = "Heuristica";
    if (!rgba || img_w <= 2 || img_h <= 2 || mask_w <= 2 || mask_h <= 2) {
        res.error = "Buffer RGBA invalido para segmentacion.";
        return res;
    }

    const std::size_t N = static_cast<std::size_t>(mask_w) * static_cast<std::size_t>(mask_h);
    std::vector<unsigned char> resized(N * 4u);
    for (int y = 0; y < mask_h; ++y) {
        const int sy = std::min(img_h - 1, (y * img_h) / mask_h);
        for (int x = 0; x < mask_w; ++x) {
            const int sx = std::min(img_w - 1, (x * img_w) / mask_w);
            const std::size_t si = (static_cast<std::size_t>(sy) * static_cast<std::size_t>(img_w) +
                                    static_cast<std::size_t>(sx)) * 4u;
            const std::size_t di = (static_cast<std::size_t>(y) * static_cast<std::size_t>(mask_w) +
                                    static_cast<std::size_t>(x)) * 4u;
            resized[di + 0] = rgba[si + 0];
            resized[di + 1] = rgba[si + 1];
            resized[di + 2] = rgba[si + 2];
            resized[di + 3] = 255;
        }
    }

    res.labels.assign(N, kUnassignedLabel);
    std::vector<float> lum(N, 0.0f);
    std::vector<float> sat(N, 0.0f);
    std::vector<float> grad(N, 0.0f);
    for (std::size_t i = 0; i < N; ++i) {
        const float r = static_cast<float>(resized[i * 4u + 0]) / 255.0f;
        const float g = static_cast<float>(resized[i * 4u + 1]) / 255.0f;
        const float b = static_cast<float>(resized[i * 4u + 2]) / 255.0f;
        const float mx = std::max({r, g, b});
        const float mn = std::min({r, g, b});
        lum[i] = 0.299f * r + 0.587f * g + 0.114f * b;
        sat[i] = (mx > 1e-4f) ? ((mx - mn) / mx) : 0.0f;
    }
    for (int y = 1; y + 1 < mask_h; ++y) {
        for (int x = 1; x + 1 < mask_w; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(mask_w) + static_cast<std::size_t>(x);
            const float gx = lum[i + 1] - lum[i - 1];
            const float gy = lum[i + static_cast<std::size_t>(mask_w)] - lum[i - static_cast<std::size_t>(mask_w)];
            grad[i] = std::sqrt(gx * gx + gy * gy);
        }
    }

    const std::uint8_t l_sky = encode_semantic_label(SemanticClass::Sky);
    const std::uint8_t l_ref = encode_semantic_label(SemanticClass::Reflective);
    const std::uint8_t l_tre = encode_semantic_label(SemanticClass::Tree);

    if (opts.detect_sky) {
        std::vector<std::uint8_t> sky_cand(N, 0);
        const int max_sky_y = (mask_h * 68) / 100;
        for (int y = 0; y < max_sky_y; ++y) {
            for (int x = 0; x < mask_w; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(mask_w) + static_cast<std::size_t>(x);
                const float r = static_cast<float>(resized[i * 4u + 0]) / 255.0f;
                const float g = static_cast<float>(resized[i * 4u + 1]) / 255.0f;
                const float b = static_cast<float>(resized[i * 4u + 2]) / 255.0f;
                const bool blue_sky = (b > r + 0.06f && b > g - 0.02f && lum[i] > 0.42f && grad[i] < 0.075f);
                const bool overcast = (lum[i] > 0.78f && sat[i] < 0.14f && grad[i] < 0.045f);
                if (blue_sky || overcast) sky_cand[i] = 1;
            }
        }
        std::vector<std::uint8_t> vis(N, 0);
        std::vector<int> q;
        for (int x = 0; x < mask_w; ++x) {
            if (sky_cand[static_cast<std::size_t>(x)]) {
                vis[static_cast<std::size_t>(x)] = 1;
                q.push_back(x);
            }
        }
        for (std::size_t h = 0; h < q.size(); ++h) {
            const int idx = q[h];
            res.labels[static_cast<std::size_t>(idx)] = l_sky;
            const int cx = idx % mask_w;
            const int cy = idx / mask_w;
            const int nb[4][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};
            for (const auto& d : nb) {
                const int nx = cx + d[0];
                const int ny = cy + d[1];
                if (nx < 0 || ny < 0 || nx >= mask_w || ny >= max_sky_y) continue;
                const std::size_t ni = static_cast<std::size_t>(ny) * static_cast<std::size_t>(mask_w) + static_cast<std::size_t>(nx);
                if (!vis[ni] && sky_cand[ni]) {
                    vis[ni] = 1;
                    q.push_back(static_cast<int>(ni));
                }
            }
        }
    }

    if (opts.detect_reflective || opts.detect_trees) {
        for (int y = 1; y + 1 < mask_h; ++y) {
            for (int x = 1; x + 1 < mask_w; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * static_cast<std::size_t>(mask_w) + static_cast<std::size_t>(x);
                if (res.labels[i] != kUnassignedLabel) continue;
                if (opts.detect_reflective && lum[i] > 0.94f && sat[i] < 0.08f) {
                    res.labels[i] = l_ref;
                    continue;
                }
                if (opts.detect_trees) {
                    const float r = static_cast<float>(resized[i * 4u + 0]) / 255.0f;
                    const float g = static_cast<float>(resized[i * 4u + 1]) / 255.0f;
                    const float b = static_cast<float>(resized[i * 4u + 2]) / 255.0f;
                    if (g > r + 0.055f && g > b + 0.055f && sat[i] > 0.22f && lum[i] > 0.10f && lum[i] < 0.78f && grad[i] > 0.03f) {
                        res.labels[i] = l_tre;
                    }
                }
            }
        }
    }

    tally_label_counts(res);
    res.ok = true;
    res.used_neural_model = false;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
}

#ifdef _WIN32
bool download_file_winhttp(const wchar_t* url,
                           const std::filesystem::path& dest_path,
                           const std::atomic<bool>* cancel_flag,
                           const std::function<void(std::uint64_t done_bytes, std::uint64_t total_bytes)>& byte_cb,
                           std::string* error_out) {
    URL_COMPONENTSW uc{};
    uc.dwStructSize = sizeof(uc);
    wchar_t host[256]{};
    wchar_t path[2048]{};
    uc.lpszHostName = host;
    uc.dwHostNameLength = static_cast<DWORD>(std::size(host));
    uc.lpszUrlPath = path;
    uc.dwUrlPathLength = static_cast<DWORD>(std::size(path));
    if (!WinHttpCrackUrl(url, 0, 0, &uc)) {
        if (error_out) *error_out = "URL de descarga invalida.";
        return false;
    }

    HINTERNET hSession = WinHttpOpen(L"Observe-AI/1.3", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                                     WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) {
        if (error_out) *error_out = "WinHttpOpen fallo.";
        return false;
    }
    struct HGuard {
        HINTERNET h = nullptr;
        ~HGuard() { if (h) WinHttpCloseHandle(h); }
    };
    HGuard g_sess{hSession};

    DWORD redirect_pol = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
    WinHttpSetOption(hSession, WINHTTP_OPTION_REDIRECT_POLICY, &redirect_pol, sizeof(redirect_pol));
    WinHttpSetTimeouts(hSession, 15000, 20000, 30000, 60000);

    HINTERNET hConnect = WinHttpConnect(hSession, host, uc.nPort, 0);
    if (!hConnect) {
        if (error_out) *error_out = "No se pudo conectar al servidor de modelos (HuggingFace).";
        return false;
    }
    HGuard g_conn{hConnect};

    const DWORD flags = (uc.nScheme == INTERNET_SCHEME_HTTPS) ? WINHTTP_FLAG_SECURE : 0;
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", path, nullptr,
                                            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, flags);
    if (!hRequest) {
        if (error_out) *error_out = "WinHttpOpenRequest fallo.";
        return false;
    }
    HGuard g_req{hRequest};

    if (!WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0, WINHTTP_NO_REQUEST_DATA, 0, 0, 0) ||
        !WinHttpReceiveResponse(hRequest, nullptr)) {
        if (error_out) *error_out = "Error de red descargando modelo ONNX (verifica conexion a Internet).";
        return false;
    }

    DWORD status_code = 0;
    DWORD sc_sz = sizeof(status_code);
    WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                        WINHTTP_HEADER_NAME_BY_INDEX, &status_code, &sc_sz, WINHTTP_NO_HEADER_INDEX);
    if (status_code < 200 || status_code >= 300) {
        if (error_out) *error_out = "Error HTTP " + std::to_string(status_code) + " descargando modelo.";
        return false;
    }

    std::uint64_t total_bytes = 0;
    wchar_t cl_buf[64]{};
    DWORD cl_sz = sizeof(cl_buf);
    if (WinHttpQueryHeaders(hRequest, WINHTTP_QUERY_CONTENT_LENGTH,
                            WINHTTP_HEADER_NAME_BY_INDEX, cl_buf, &cl_sz, WINHTTP_NO_HEADER_INDEX)) {
        total_bytes = _wcstoui64(cl_buf, nullptr, 10);
    }

    std::error_code ec;
    std::filesystem::create_directories(dest_path.parent_path(), ec);
    std::filesystem::path part_path = dest_path;
    part_path += L".part";
    std::ofstream ofs(part_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        if (error_out) *error_out = "No se pudo escribir archivo de modelo en disco.";
        return false;
    }

    std::vector<char> buf(65536);
    std::uint64_t done_bytes = 0;
    for (;;) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            ofs.close();
            std::filesystem::remove(part_path, ec);
            if (error_out) *error_out = "Descarga cancelada por el usuario.";
            return false;
        }
        DWORD avail = 0;
        if (!WinHttpQueryDataAvailable(hRequest, &avail)) {
            ofs.close();
            std::filesystem::remove(part_path, ec);
            if (error_out) *error_out = "Conexion interrumpida descargando modelo ONNX.";
            return false;
        }
        if (avail == 0) break;
        const DWORD to_read = std::min<DWORD>(avail, static_cast<DWORD>(buf.size()));
        DWORD read_n = 0;
        if (!WinHttpReadData(hRequest, buf.data(), to_read, &read_n)) {
            ofs.close();
            std::filesystem::remove(part_path, ec);
            if (error_out) *error_out = "Error leyendo bytes del modelo ONNX.";
            return false;
        }
        if (read_n == 0) break;
        ofs.write(buf.data(), static_cast<std::streamsize>(read_n));
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(part_path, ec);
            if (error_out) *error_out = "Error escribiendo disco durante descarga del modelo.";
            return false;
        }
        done_bytes += read_n;
        if (byte_cb) byte_cb(done_bytes, total_bytes);
    }
    ofs.close();

    if (done_bytes < 1024u * 1024u) {
        std::filesystem::remove(part_path, ec);
        if (error_out) *error_out = "El archivo descargado es demasiado pequeno o corrupto.";
        return false;
    }

    std::filesystem::remove(dest_path, ec);
    ec.clear();
    std::filesystem::rename(part_path, dest_path, ec);
    if (ec) {
        std::filesystem::remove(part_path, ec);
        if (error_out) *error_out = "No se pudo mover el modelo descargado a su destino final.";
        return false;
    }
    return true;
}
#endif

// Bilinear sample from RGBA image (in [0..255] floats per channel)
void sample_rgba_bilinear(const unsigned char* rgba,
                          int w,
                          int h,
                          float fx,
                          float fy,
                          float& r,
                          float& g,
                          float& b) noexcept {
    const float x = std::clamp(fx, 0.0f, static_cast<float>(w - 1));
    const float y = std::clamp(fy, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(w - 1, x0 + 1);
    const int y1 = std::min(h - 1, y0 + 1);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);

    const std::size_t i00 = (static_cast<std::size_t>(y0) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x0)) * 4u;
    const std::size_t i10 = (static_cast<std::size_t>(y0) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x1)) * 4u;
    const std::size_t i01 = (static_cast<std::size_t>(y1) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x0)) * 4u;
    const std::size_t i11 = (static_cast<std::size_t>(y1) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x1)) * 4u;

    auto lerp4 = [&](int ch) -> float {
        const float top = static_cast<float>(rgba[i00 + ch]) * (1.0f - tx) + static_cast<float>(rgba[i10 + ch]) * tx;
        const float bot = static_cast<float>(rgba[i01 + ch]) * (1.0f - tx) + static_cast<float>(rgba[i11 + ch]) * tx;
        return top * (1.0f - ty) + bot * ty;
    };
    r = lerp4(0);
    g = lerp4(1);
    b = lerp4(2);
}

// Bilinear sample from interleaved RGB float [0..1] image
void sample_rgb_f32_bilinear(const float* rgb01,
                             int w,
                             int h,
                             float fx,
                             float fy,
                             float& r,
                             float& g,
                             float& b) noexcept {
    const float x = std::clamp(fx, 0.0f, static_cast<float>(w - 1));
    const float y = std::clamp(fy, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = std::min(w - 1, x0 + 1);
    const int y1 = std::min(h - 1, y0 + 1);
    const float tx = x - static_cast<float>(x0);
    const float ty = y - static_cast<float>(y0);

    const std::size_t i00 = (static_cast<std::size_t>(y0) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x0)) * 3u;
    const std::size_t i10 = (static_cast<std::size_t>(y0) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x1)) * 3u;
    const std::size_t i01 = (static_cast<std::size_t>(y1) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x0)) * 3u;
    const std::size_t i11 = (static_cast<std::size_t>(y1) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x1)) * 3u;

    auto lerp3 = [&](int ch) -> float {
        const float top = rgb01[i00 + ch] * (1.0f - tx) + rgb01[i10 + ch] * tx;
        const float bot = rgb01[i01 + ch] * (1.0f - tx) + rgb01[i11 + ch] * tx;
        return top * (1.0f - ty) + bot * ty;
    };
    r = lerp3(0);
    g = lerp3(1);
    b = lerp3(2);
}

} // namespace

struct AiVisionEngine::Impl {
    mutable std::mutex mtx;
    std::filesystem::path models_dir;
    std::string active_provider = "Heuristica";

#if defined(OBSERVE_HAS_ONNXRUNTIME)
    std::unique_ptr<Ort::Env> env;
    std::unique_ptr<Ort::Session> scene_sess;
    std::string scene_input_name;
    std::string scene_output_name;
    std::string scene_provider_name;

    std::unique_ptr<Ort::Session> sam_enc_sess;
    std::unique_ptr<Ort::Session> sam_dec_sess;
    std::string sam_enc_input_name;
    std::string sam_enc_output_name;
    bool sam_enc_is_nhwc = false;
    bool sam_enc_expects_255_range = false;
    bool sam_enc_is_uint8 = false;
    std::string sam_provider_name;

    std::unique_ptr<Ort::Session> depth_sess;
    std::string depth_input_name;
    std::string depth_output_name;
    std::string depth_provider_name;
    int depth_fixed_h = 518;
    int depth_fixed_w = 518;
    bool depth_dynamic_hw = false;

    // Cached MobileSAM image embedding for active photo
    std::string cached_sam_photo_id;
    int cached_sam_orig_w = 0;
    int cached_sam_orig_h = 0;
    int cached_sam_resized_w = 0;
    int cached_sam_resized_h = 0;
    std::vector<float> cached_sam_embedding;
    std::vector<int64_t> cached_sam_emb_shape;

    Impl() : models_dir(AiVisionEngine::default_models_dir()) {
        try {
            env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "ObserveAI");
        } catch (...) {
            env.reset();
        }
    }

    std::unique_ptr<Ort::Session> create_session_with_dml_fallback(
        const std::filesystem::path& model_path,
        std::string& out_provider,
        std::string* err_out,
        bool allow_dml = true) {
        if (!env) {
            if (err_out) *err_out = "ONNX Runtime Env no inicializado.";
            return nullptr;
        }

#if defined(OBSERVE_HAS_DIRECTML)
        // Attempt hardware DirectML GPU execution first (works on NVIDIA, AMD & Intel DX12 GPUs!)
        if (allow_dml) {
            try {
                Ort::SessionOptions opts;
                opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
                opts.DisableMemPattern(); // Required by DirectML EP
                opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
                OrtStatus* dml_st = OrtSessionOptionsAppendExecutionProvider_DML(opts, 0);
                if (dml_st == nullptr) {
                    auto sess = std::make_unique<Ort::Session>(*env, model_path.c_str(), opts);
                    out_provider = "DirectML GPU";
                    active_provider = "DirectML GPU";
                    return sess;
                }
                Ort::GetApi().ReleaseStatus(dml_st);
            } catch (...) {
                // Silently fall back to multi-threaded CPU execution provider below
            }
        }
#else
        (void)allow_dml;
#endif

        try {
            Ort::SessionOptions opts;
            opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            opts.SetIntraOpNumThreads(0); // Auto-use physical CPU cores
            auto sess = std::make_unique<Ort::Session>(*env, model_path.c_str(), opts);
            out_provider = "CPU ONNX";
            if (active_provider == "Heuristica") active_provider = "CPU ONNX";
            return sess;
        } catch (const std::exception& ex) {
            if (err_out) *err_out = std::string("Error cargando modelo ONNX: ") + ex.what();
            return nullptr;
        }
    }

    bool ensure_scene_session_locked(std::string* err_out) {
        if (scene_sess) return true;
        const auto p = models_dir / kSceneModelFilename;
        if (!file_looks_valid_onnx(p)) {
            if (err_out) *err_out = "Modelo ADE20K no descargado.";
            return false;
        }
        scene_sess = create_session_with_dml_fallback(p, scene_provider_name, err_out);
        if (!scene_sess) return false;

        Ort::AllocatorWithDefaultOptions alloc;
        scene_input_name = scene_sess->GetInputNameAllocated(0, alloc).get();
        scene_output_name = scene_sess->GetOutputNameAllocated(0, alloc).get();
        return true;
    }

    bool ensure_sam_sessions_locked(std::string* err_out) {
        if (sam_enc_sess && sam_dec_sess) return true;
        const auto p_enc = models_dir / kSamEncoderFilename;
        const auto p_dec = models_dir / kSamDecoderFilename;
        if (!file_looks_valid_onnx(p_enc) || !file_looks_valid_onnx(p_dec)) {
            if (err_out) *err_out = "Modelos MobileSAM no descargados.";
            return false;
        }
        if (!sam_enc_sess) {
            // MobileSAM TinyViT encoder hits known DirectML DX12 NaN in dynamic pad/attention on many GPUs.
            // Multi-threaded CPU ONNX runs deterministically (~0.7s, cached per photo) while ADE20K uses DirectML GPU.
            sam_enc_sess = create_session_with_dml_fallback(p_enc, sam_provider_name, err_out, false);
            if (!sam_enc_sess) return false;
            Ort::AllocatorWithDefaultOptions alloc;
            sam_enc_input_name = sam_enc_sess->GetInputNameAllocated(0, alloc).get();
            sam_enc_output_name = sam_enc_sess->GetOutputNameAllocated(0, alloc).get();

            // Inspect encoder input shape & element type (NCHW float vs HWC float/uint8)
            const auto info = sam_enc_sess->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
            const auto shape = info.GetShape();
            const auto etype = info.GetElementType();
            sam_enc_is_nhwc = (shape.size() == 3 && shape[2] == 3) || (shape.size() == 4 && shape[3] == 3);
            sam_enc_expects_255_range = (shape.size() == 3); // Raw HWC SAM exports normalize internally
            sam_enc_is_uint8 = (etype == ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8);
        }
        if (!sam_dec_sess) {
            std::string dec_prov;
            sam_dec_sess = create_session_with_dml_fallback(p_dec, dec_prov, err_out);
            if (!sam_dec_sess) return false;
        }
        return true;
    }

    bool ensure_depth_session_locked(std::string* err_out) {
        if (depth_sess) return true;
        const auto p = models_dir / kDepthModelFilename;
        if (!file_looks_valid_onnx(p)) {
            if (err_out) *err_out = "Modelo Depth Anything V2 Small no descargado.";
            return false;
        }
        depth_sess = create_session_with_dml_fallback(p, depth_provider_name, err_out, true);
        if (!depth_sess) return false;

        Ort::AllocatorWithDefaultOptions alloc;
        depth_input_name = depth_sess->GetInputNameAllocated(0, alloc).get();
        depth_output_name = depth_sess->GetOutputNameAllocated(0, alloc).get();

        const auto info = depth_sess->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        const auto shape = info.GetShape(); // Expected [1, 3, H, W] (possibly dynamic -1)
        if (shape.size() == 4 && shape[2] > 0 && shape[3] > 0) {
            depth_fixed_h = static_cast<int>(shape[2]);
            depth_fixed_w = static_cast<int>(shape[3]);
            depth_dynamic_hw = false;
        } else {
            depth_fixed_h = 518;
            depth_fixed_w = 518;
            depth_dynamic_hw = true;
        }
        return true;
    }
#else
    Impl() : models_dir(AiVisionEngine::default_models_dir()) {}
#endif
};

AiVisionEngine::AiVisionEngine() : impl_(std::make_unique<Impl>()) {}
AiVisionEngine::~AiVisionEngine() = default;

AiVisionEngine& AiVisionEngine::instance() {
    static AiVisionEngine s_engine;
    return s_engine;
}

std::filesystem::path AiVisionEngine::default_models_dir() {
#ifdef _WIN32
    wchar_t appdata[MAX_PATH]{};
    const DWORD n = GetEnvironmentVariableW(L"APPDATA", appdata, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        return std::filesystem::path(appdata) / L"Observe" / L"models";
    }
#endif
    std::error_code ec;
    return std::filesystem::temp_directory_path(ec) / "Observe" / "models";
}

AiVisionStatus AiVisionEngine::status() const {
    std::lock_guard<std::mutex> lk(impl_->mtx);
    AiVisionStatus st;
    st.models_dir = impl_->models_dir;
#if defined(OBSERVE_HAS_ONNXRUNTIME)
    st.onnx_compiled = true;
    st.scene_session_loaded = (impl_->scene_sess != nullptr);
    st.sam_session_loaded = (impl_->sam_enc_sess != nullptr && impl_->sam_dec_sess != nullptr);
    st.depth_session_loaded = (impl_->depth_sess != nullptr);
#endif
#if defined(OBSERVE_HAS_DIRECTML)
    st.directml_compiled = true;
#endif
    st.scene_model_present = file_looks_valid_onnx(impl_->models_dir / kSceneModelFilename);
    st.sam_models_present = file_looks_valid_onnx(impl_->models_dir / kSamEncoderFilename) &&
                            file_looks_valid_onnx(impl_->models_dir / kSamDecoderFilename);
    st.depth_model_present = file_looks_valid_onnx(impl_->models_dir / kDepthModelFilename);
    st.active_provider = impl_->active_provider;
    return st;
}

bool AiVisionEngine::download_missing_models(
    const std::atomic<bool>* cancel_flag,
    const std::function<void(float, const std::string&)>& progress_cb,
    std::string* error_out) {
#ifndef _WIN32
    (void)cancel_flag; (void)progress_cb;
    if (error_out) *error_out = "Descarga WinHTTP disponible solo en Windows.";
    return false;
#else
    struct Item {
        const char* filename;
        const wchar_t* url;
        const char* label;
    };
    const std::array<Item, 4> items = {{
        {kSceneModelFilename, kSceneModelUrl, "ADE20K Escena (227 MB)"},
        {kSamEncoderFilename, kSamEncoderUrl, "MobileSAM Encoder (27 MB)"},
        {kSamDecoderFilename, kSamDecoderUrl, "MobileSAM Decoder (16 MB)"},
        {kDepthModelFilename, kDepthModelUrl, "Depth Anything V2 Small (95 MB)"}
    }};

    const std::filesystem::path dir = default_models_dir();
    for (std::size_t idx = 0; idx < items.size(); ++idx) {
        const auto dest = dir / items[idx].filename;
        if (file_looks_valid_onnx(dest)) {
            if (progress_cb) {
                progress_cb(static_cast<float>(idx + 1) / static_cast<float>(items.size()),
                            std::string("Listo: ") + items[idx].label);
            }
            continue;
        }
        const float base_p = static_cast<float>(idx) / static_cast<float>(items.size());
        const float span_p = 1.0f / static_cast<float>(items.size());
        if (progress_cb) {
            progress_cb(base_p, std::string("Descargando ") + items[idx].label + "...");
        }
        const bool ok = download_file_winhttp(
            items[idx].url,
            dest,
            cancel_flag,
            [&](std::uint64_t done, std::uint64_t total) {
                if (!progress_cb) return;
                const float f = (total > 0) ? std::clamp(static_cast<float>(done) / static_cast<float>(total), 0.0f, 1.0f) : 0.5f;
                const int mb_done = static_cast<int>(done / (1024u * 1024u));
                const int mb_tot = static_cast<int>(total / (1024u * 1024u));
                progress_cb(base_p + span_p * f,
                            std::string("Descargando ") + items[idx].label + " (" +
                            std::to_string(mb_done) + "/" + std::to_string(std::max(1, mb_tot)) + " MB)");
            },
            error_out);
        if (!ok) return false;
    }
    if (progress_cb) progress_cb(1.0f, "Modelos IA listos.");
    return true;
#endif
}

AiSceneSegmentResult AiVisionEngine::segment_scene_rgba(const unsigned char* rgba,
                                                        int img_w,
                                                        int img_h,
                                                        int mask_w,
                                                        int mask_h,
                                                        const AiSegmentOptions& opts) {
    if (!rgba || img_w <= 2 || img_h <= 2 || mask_w <= 2 || mask_h <= 2) {
        AiSceneSegmentResult bad;
        bad.error = "Imagen o mascara invalida.";
        return bad;
    }

#if defined(OBSERVE_HAS_ONNXRUNTIME)
    {
        std::lock_guard<std::mutex> lk(impl_->mtx);
        std::string load_err;
        if (impl_->ensure_scene_session_locked(&load_err)) {
            const auto t0 = std::chrono::steady_clock::now();
            try {
                // Prepare [1, 3, 512, 512] ImageNet-normalized NCHW input for UPerNet-ConvNeXt-Tiny-ADE20K
                constexpr int kInSize = 512;
                constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
                constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};
                std::vector<float> input_tensor(1u * 3u * kInSize * kInSize);
                const std::size_t plane = static_cast<std::size_t>(kInSize) * static_cast<std::size_t>(kInSize);

                for (int y = 0; y < kInSize; ++y) {
                    const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(kInSize) - 0.5f;
                    for (int x = 0; x < kInSize; ++x) {
                        const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(kInSize) - 0.5f;
                        float r = 0.0f, g = 0.0f, b = 0.0f;
                        sample_rgba_bilinear(rgba, img_w, img_h, fx, fy, r, g, b);
                        const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(kInSize) + static_cast<std::size_t>(x);
                        input_tensor[0u * plane + idx] = (r / 255.0f - kMean[0]) / kStd[0];
                        input_tensor[1u * plane + idx] = (g / 255.0f - kMean[1]) / kStd[1];
                        input_tensor[2u * plane + idx] = (b / 255.0f - kMean[2]) / kStd[2];
                    }
                }

                const std::array<int64_t, 4> in_shape = {1, 3, kInSize, kInSize};
                Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
                Ort::Value in_val = Ort::Value::CreateTensor<float>(
                    mem, input_tensor.data(), input_tensor.size(), in_shape.data(), in_shape.size());

                const char* in_names[1] = {impl_->scene_input_name.c_str()};
                const char* out_names[1] = {impl_->scene_output_name.c_str()};
                auto outputs = impl_->scene_sess->Run(
                    Ort::RunOptions{nullptr}, in_names, &in_val, 1, out_names, 1);

                const auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
                const auto out_shape = out_info.GetShape(); // Expected [1, 150, 128, 128]
                if (out_shape.size() == 4 && out_shape[1] >= 100 && out_shape[2] > 0 && out_shape[3] > 0) {
                    const int C = static_cast<int>(out_shape[1]);
                    const int LH = static_cast<int>(out_shape[2]);
                    const int LW = static_cast<int>(out_shape[3]);
                    const float* logits = outputs[0].GetTensorData<float>();
                    const std::size_t lplane = static_cast<std::size_t>(LH) * static_cast<std::size_t>(LW);

                    // Pre-map ADE20K classes once and compute per-logit-cell argmax + runner-up margin
                    // For smooth crisp mask boundaries, bilinearly interpolate logits for top candidate classes
                    std::vector<std::uint8_t> ade_lut(static_cast<std::size_t>(C), kUnassignedLabel);
                    for (int c = 0; c < C; ++c) {
                        ade_lut[static_cast<std::size_t>(c)] = map_ade20k_class_to_observe(c, opts);
                    }

                    // Collapse 150 ADE20K channels down to 11 Observe channels (0..10) at 128x128 by max-logit per Observe class,
                    // then bilinearly upsample those 11 smooth logit maps to (mask_w x mask_h) before final argmax!
                    // This is 13x faster than upsampling 150 channels and gives razor-sharp anti-aliased edges!
                    constexpr int kObsC = 11; // 0 = unassigned/other, 1..10 = SemanticClass
                    std::vector<float> obs_logits(static_cast<std::size_t>(kObsC) * lplane, -1e9f);
                    for (int c = 0; c < C; ++c) {
                        const int oc = static_cast<int>(ade_lut[static_cast<std::size_t>(c)]);
                        const float* src = logits + static_cast<std::size_t>(c) * lplane;
                        float* dst = obs_logits.data() + static_cast<std::size_t>(oc) * lplane;
                        for (std::size_t p = 0; p < lplane; ++p) {
                            if (src[p] > dst[p]) dst[p] = src[p];
                        }
                    }

                    AiSceneSegmentResult res;
                    res.labels.assign(static_cast<std::size_t>(mask_w) * static_cast<std::size_t>(mask_h), kUnassignedLabel);
                    for (int y = 0; y < mask_h; ++y) {
                        const float fy = std::clamp((static_cast<float>(y) + 0.5f) * static_cast<float>(LH) / static_cast<float>(mask_h) - 0.5f,
                                                    0.0f, static_cast<float>(LH - 1));
                        const int y0 = static_cast<int>(fy);
                        const int y1 = std::min(LH - 1, y0 + 1);
                        const float ty = fy - static_cast<float>(y0);

                        for (int x = 0; x < mask_w; ++x) {
                            const float fx = std::clamp((static_cast<float>(x) + 0.5f) * static_cast<float>(LW) / static_cast<float>(mask_w) - 0.5f,
                                                        0.0f, static_cast<float>(LW - 1));
                            const int x0 = static_cast<int>(fx);
                            const int x1 = std::min(LW - 1, x0 + 1);
                            const float tx = fx - static_cast<float>(x0);

                            const std::size_t i00 = static_cast<std::size_t>(y0) * static_cast<std::size_t>(LW) + static_cast<std::size_t>(x0);
                            const std::size_t i10 = static_cast<std::size_t>(y0) * static_cast<std::size_t>(LW) + static_cast<std::size_t>(x1);
                            const std::size_t i01 = static_cast<std::size_t>(y1) * static_cast<std::size_t>(LW) + static_cast<std::size_t>(x0);
                            const std::size_t i11 = static_cast<std::size_t>(y1) * static_cast<std::size_t>(LW) + static_cast<std::size_t>(x1);

                            int best_oc = 0;
                            float best_v = -1e9f;
                            for (int oc = 0; oc < kObsC; ++oc) {
                                const float* ch = obs_logits.data() + static_cast<std::size_t>(oc) * lplane;
                                const float top = ch[i00] * (1.0f - tx) + ch[i10] * tx;
                                const float bot = ch[i01] * (1.0f - tx) + ch[i11] * tx;
                                const float v = top * (1.0f - ty) + bot * ty;
                                if (v > best_v) {
                                    best_v = v;
                                    best_oc = oc;
                                }
                            }
                            res.labels[static_cast<std::size_t>(y) * static_cast<std::size_t>(mask_w) + static_cast<std::size_t>(x)] =
                                static_cast<std::uint8_t>(best_oc);
                        }
                    }

                    tally_label_counts(res);
                    res.ok = true;
                    res.used_neural_model = true;
                    res.backend_name = impl_->scene_provider_name;
                    res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    return res;
                }
            } catch (const std::exception& ex) {
                if (!opts.allow_heuristic_fallback) {
                    AiSceneSegmentResult fail;
                    fail.error = std::string("Inferencia ADE20K fallo: ") + ex.what();
                    return fail;
                }
            }
        } else if (!opts.allow_heuristic_fallback) {
            AiSceneSegmentResult fail;
            fail.error = load_err;
            return fail;
        }
    }
#endif

    if (opts.allow_heuristic_fallback) {
        return run_heuristic_scene_segment(rgba, img_w, img_h, mask_w, mask_h, opts);
    }
    AiSceneSegmentResult fail;
    fail.error = "ONNX Runtime no disponible.";
    return fail;
}

AiSamClickResult AiVisionEngine::segment_sam_points_rgba(const std::string& photo_id,
                                                         const unsigned char* rgba,
                                                         int img_w,
                                                         int img_h,
                                                         int mask_w,
                                                         int mask_h,
                                                         const std::vector<AiSamPointPrompt>& prompts) {
    AiSamClickResult res;
    if (!rgba || img_w <= 2 || img_h <= 2 || mask_w <= 2 || mask_h <= 2 || prompts.empty()) {
        res.error = "Parametros invalidos para MobileSAM.";
        return res;
    }

#if !defined(OBSERVE_HAS_ONNXRUNTIME)
    (void)photo_id;
    res.error = "ONNX Runtime no compilado.";
    return res;
#else
    std::lock_guard<std::mutex> lk(impl_->mtx);
    std::string load_err;
    if (!impl_->ensure_sam_sessions_locked(&load_err)) {
        res.error = load_err;
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        constexpr int kSamSize = 1024;
        const float scale_long = static_cast<float>(kSamSize) / static_cast<float>(std::max(img_w, img_h));
        const int new_w = std::clamp(static_cast<int>(std::round(static_cast<float>(img_w) * scale_long)), 1, kSamSize);
        const int new_h = std::clamp(static_cast<int>(std::round(static_cast<float>(img_h) * scale_long)), 1, kSamSize);

        // 1. Compute (or reuse cached!) MobileSAM 1x256x64x64 image embedding
        if (impl_->cached_sam_photo_id != photo_id ||
            impl_->cached_sam_orig_w != img_w ||
            impl_->cached_sam_orig_h != img_h ||
            impl_->cached_sam_embedding.empty()) {

            constexpr float kSamMean[3] = {123.675f, 116.28f, 103.53f};
            constexpr float kSamStd[3]  = {58.395f, 57.12f, 57.375f};

            std::vector<float> enc_in_f32;
            std::vector<std::uint8_t> enc_in_u8;
            std::vector<int64_t> enc_shape;

            if (impl_->sam_enc_is_nhwc) {
                // Acly/MobileSAM raw HWC encoder expects RGB resized to longest-side=1024 (new_h x new_w x 3),
                // NOT full unresized camera dimensions (the graph handles internal normalization + padding to 1024).
                const int ew = impl_->sam_enc_expects_255_range ? new_w : kSamSize;
                const int eh = impl_->sam_enc_expects_255_range ? new_h : kSamSize;
                if (impl_->sam_enc_is_uint8) {
                    enc_in_u8.assign(static_cast<std::size_t>(eh) * static_cast<std::size_t>(ew) * 3u, 0u);
                    for (int y = 0; y < new_h; ++y) {
                        const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(new_h) - 0.5f;
                        for (int x = 0; x < new_w; ++x) {
                            const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(new_w) - 0.5f;
                            float r = 0.0f, g = 0.0f, b = 0.0f;
                            sample_rgba_bilinear(rgba, img_w, img_h, fx, fy, r, g, b);
                            const std::size_t di = (static_cast<std::size_t>(y) * static_cast<std::size_t>(ew) + static_cast<std::size_t>(x)) * 3u;
                            enc_in_u8[di + 0] = static_cast<std::uint8_t>(std::clamp(std::round(r), 0.0f, 255.0f));
                            enc_in_u8[di + 1] = static_cast<std::uint8_t>(std::clamp(std::round(g), 0.0f, 255.0f));
                            enc_in_u8[di + 2] = static_cast<std::uint8_t>(std::clamp(std::round(b), 0.0f, 255.0f));
                        }
                    }
                } else {
                    enc_in_f32.assign(static_cast<std::size_t>(eh) * static_cast<std::size_t>(ew) * 3u, 0.0f);
                    for (int y = 0; y < new_h; ++y) {
                        const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(new_h) - 0.5f;
                        for (int x = 0; x < new_w; ++x) {
                            const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(new_w) - 0.5f;
                            float r = 0.0f, g = 0.0f, b = 0.0f;
                            sample_rgba_bilinear(rgba, img_w, img_h, fx, fy, r, g, b);
                            const std::size_t di = (static_cast<std::size_t>(y) * static_cast<std::size_t>(ew) + static_cast<std::size_t>(x)) * 3u;
                            if (impl_->sam_enc_expects_255_range) {
                                enc_in_f32[di + 0] = r; enc_in_f32[di + 1] = g; enc_in_f32[di + 2] = b;
                            } else {
                                enc_in_f32[di + 0] = (r - kSamMean[0]) / kSamStd[0];
                                enc_in_f32[di + 1] = (g - kSamMean[1]) / kSamStd[1];
                                enc_in_f32[di + 2] = (b - kSamMean[2]) / kSamStd[2];
                            }
                        }
                    }
                }
                if (impl_->sam_enc_expects_255_range) enc_shape = {eh, ew, 3};
                else enc_shape = {1, eh, ew, 3};
            } else {
                // Standard NCHW [1, 3, 1024, 1024] padded bottom-right with zeros after SAM normalization
                const std::size_t plane = static_cast<std::size_t>(kSamSize) * static_cast<std::size_t>(kSamSize);
                enc_in_f32.assign(3u * plane, 0.0f);
                for (int y = 0; y < new_h; ++y) {
                    const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(new_h) - 0.5f;
                    for (int x = 0; x < new_w; ++x) {
                        const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(new_w) - 0.5f;
                        float r = 0.0f, g = 0.0f, b = 0.0f;
                        sample_rgba_bilinear(rgba, img_w, img_h, fx, fy, r, g, b);
                        const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(kSamSize) + static_cast<std::size_t>(x);
                        enc_in_f32[0u * plane + idx] = (r - kSamMean[0]) / kSamStd[0];
                        enc_in_f32[1u * plane + idx] = (g - kSamMean[1]) / kSamStd[1];
                        enc_in_f32[2u * plane + idx] = (b - kSamMean[2]) / kSamStd[2];
                    }
                }
                enc_shape = {1, 3, kSamSize, kSamSize};
            }

            Ort::Value enc_val = impl_->sam_enc_is_uint8
                ? Ort::Value::CreateTensor<std::uint8_t>(
                    mem, enc_in_u8.data(), enc_in_u8.size(), enc_shape.data(), enc_shape.size())
                : Ort::Value::CreateTensor<float>(
                    mem, enc_in_f32.data(), enc_in_f32.size(), enc_shape.data(), enc_shape.size());
            const char* enc_in_names[1] = {impl_->sam_enc_input_name.c_str()};
            const char* enc_out_names[1] = {impl_->sam_enc_output_name.c_str()};
            auto enc_out = impl_->sam_enc_sess->Run(
                Ort::RunOptions{nullptr}, enc_in_names, &enc_val, 1, enc_out_names, 1);

            const auto emb_info = enc_out[0].GetTensorTypeAndShapeInfo();
            impl_->cached_sam_emb_shape = emb_info.GetShape();
            const std::size_t emb_cnt = emb_info.GetElementCount();
            const float* emb_ptr = enc_out[0].GetTensorData<float>();

            // Guard against DirectML numerical NaN on certain GPUs/drivers: auto-fallback to CPU ONNX
            bool emb_has_nan = false;
            for (std::size_t k = 0; k < std::min<std::size_t>(emb_cnt, 1024u); ++k) {
                if (!std::isfinite(emb_ptr[k])) { emb_has_nan = true; break; }
            }
            if (emb_has_nan && impl_->sam_provider_name == "DirectML GPU") {
                std::string cpu_err;
                auto cpu_enc = impl_->create_session_with_dml_fallback(
                    impl_->models_dir / kSamEncoderFilename, impl_->sam_provider_name, &cpu_err, false);
                if (cpu_enc) {
                    impl_->sam_enc_sess = std::move(cpu_enc);
                    enc_out = impl_->sam_enc_sess->Run(
                        Ort::RunOptions{nullptr}, enc_in_names, &enc_val, 1, enc_out_names, 1);
                    emb_ptr = enc_out[0].GetTensorData<float>();
                }
            }

            impl_->cached_sam_embedding.assign(emb_ptr, emb_ptr + emb_cnt);
            impl_->cached_sam_photo_id = photo_id;
            impl_->cached_sam_orig_w = img_w;
            impl_->cached_sam_orig_h = img_h;
            impl_->cached_sam_resized_w = new_w;
            impl_->cached_sam_resized_h = new_h;
        }

        // 2. Run fast MobileSAM Mask Decoder (~10-15 ms!) with prompt points + SAM padding point (-1)
        const std::size_t n_pts = prompts.size() + 1u;
        std::vector<float> pt_coords(n_pts * 2u, 0.0f);
        std::vector<float> pt_labels(n_pts, -1.0f);
        const float sx_to_1024 = static_cast<float>(impl_->cached_sam_resized_w) / static_cast<float>(mask_w);
        const float sy_to_1024 = static_cast<float>(impl_->cached_sam_resized_h) / static_cast<float>(mask_h);
        for (std::size_t i = 0; i < prompts.size(); ++i) {
            pt_coords[i * 2u + 0u] = prompts[i].x * sx_to_1024;
            pt_coords[i * 2u + 1u] = prompts[i].y * sy_to_1024;
            pt_labels[i] = prompts[i].positive ? 1.0f : 0.0f;
        }
        // Trailing SAM padding point: (0, 0), label = -1
        pt_coords[(n_pts - 1u) * 2u + 0u] = 0.0f;
        pt_coords[(n_pts - 1u) * 2u + 1u] = 0.0f;
        pt_labels[n_pts - 1u] = -1.0f;

        std::vector<float> mask_in(1u * 1u * 256u * 256u, 0.0f);
        float has_mask_in[1] = {0.0f};
        float orig_im_sz[2] = {static_cast<float>(mask_h), static_cast<float>(mask_w)};

        const std::array<int64_t, 3> coords_shape = {1, static_cast<int64_t>(n_pts), 2};
        const std::array<int64_t, 2> labels_shape = {1, static_cast<int64_t>(n_pts)};
        const std::array<int64_t, 4> min_shape    = {1, 1, 256, 256};
        const std::array<int64_t, 1> has_shape    = {1};
        const std::array<int64_t, 1> orig_shape   = {2};

        Ort::AllocatorWithDefaultOptions alloc;
        const std::size_t n_dec_in = impl_->sam_dec_sess->GetInputCount();
        std::vector<std::string> dec_in_name_strs;
        std::vector<const char*> dec_in_names;
        std::vector<Ort::Value> dec_in_vals;
        dec_in_name_strs.reserve(n_dec_in);
        dec_in_names.reserve(n_dec_in);
        dec_in_vals.reserve(n_dec_in);

        for (std::size_t i = 0; i < n_dec_in; ++i) {
            dec_in_name_strs.push_back(impl_->sam_dec_sess->GetInputNameAllocated(i, alloc).get());
            const std::string& nm = dec_in_name_strs.back();
            dec_in_names.push_back(nm.c_str());
            if (nm.find("embed") != std::string::npos) {
                dec_in_vals.push_back(Ort::Value::CreateTensor<float>(
                    mem, impl_->cached_sam_embedding.data(), impl_->cached_sam_embedding.size(),
                    impl_->cached_sam_emb_shape.data(), impl_->cached_sam_emb_shape.size()));
            } else if (nm.find("coord") != std::string::npos) {
                dec_in_vals.push_back(Ort::Value::CreateTensor<float>(
                    mem, pt_coords.data(), pt_coords.size(), coords_shape.data(), coords_shape.size()));
            } else if (nm.find("label") != std::string::npos) {
                dec_in_vals.push_back(Ort::Value::CreateTensor<float>(
                    mem, pt_labels.data(), pt_labels.size(), labels_shape.data(), labels_shape.size()));
            } else if (nm.find("has_mask") != std::string::npos) {
                dec_in_vals.push_back(Ort::Value::CreateTensor<float>(
                    mem, has_mask_in, 1, has_shape.data(), has_shape.size()));
            } else if (nm.find("mask_input") != std::string::npos) {
                dec_in_vals.push_back(Ort::Value::CreateTensor<float>(
                    mem, mask_in.data(), mask_in.size(), min_shape.data(), min_shape.size()));
            } else if (nm.find("orig") != std::string::npos) {
                dec_in_vals.push_back(Ort::Value::CreateTensor<float>(
                    mem, orig_im_sz, 2, orig_shape.data(), orig_shape.size()));
            } else {
                res.error = "Entrada desconocida en MobileSAM decoder: " + nm;
                return res;
            }
        }

        const std::size_t n_dec_out = impl_->sam_dec_sess->GetOutputCount();
        std::vector<std::string> dec_out_name_strs;
        std::vector<const char*> dec_out_names;
        dec_out_name_strs.reserve(n_dec_out);
        dec_out_names.reserve(n_dec_out);
        for (std::size_t i = 0; i < n_dec_out; ++i) {
            dec_out_name_strs.push_back(impl_->sam_dec_sess->GetOutputNameAllocated(i, alloc).get());
        }
        for (const auto& s : dec_out_name_strs) {
            dec_out_names.push_back(s.c_str());
        }

        auto dec_outs = impl_->sam_dec_sess->Run(
            Ort::RunOptions{nullptr},
            dec_in_names.data(), dec_in_vals.data(), dec_in_vals.size(),
            dec_out_names.data(), dec_out_names.size());

        // Find primary mask output (`masks`) and optional `iou_predictions`
        int mask_out_idx = 0;
        int iou_out_idx = -1;
        for (std::size_t i = 0; i < dec_out_name_strs.size(); ++i) {
            if (dec_out_name_strs[i] == "masks") mask_out_idx = static_cast<int>(i);
            if (dec_out_name_strs[i].find("iou") != std::string::npos) iou_out_idx = static_cast<int>(i);
        }

        // Guard against DirectML NaN in MobileSAM decoder (LayerNorm/Attention edge cases on DX12)
        bool dec_has_nan = false;
        if (iou_out_idx >= 0) {
            const float* ious_chk = dec_outs[static_cast<std::size_t>(iou_out_idx)].GetTensorData<float>();
            if (!std::isfinite(ious_chk[0])) dec_has_nan = true;
        }
        if (dec_has_nan) {
            std::string dec_prov;
            std::string cpu_err;
            auto cpu_dec = impl_->create_session_with_dml_fallback(
                impl_->models_dir / kSamDecoderFilename, dec_prov, &cpu_err, false);
            if (cpu_dec) {
                impl_->sam_dec_sess = std::move(cpu_dec);
                dec_outs = impl_->sam_dec_sess->Run(
                    Ort::RunOptions{nullptr},
                    dec_in_names.data(), dec_in_vals.data(), dec_in_vals.size(),
                    dec_out_names.data(), dec_out_names.size());
            }
        }

        const auto m_info = dec_outs[static_cast<std::size_t>(mask_out_idx)].GetTensorTypeAndShapeInfo();
        const auto m_shape = m_info.GetShape(); // [1, M, H, W]
        if (m_shape.size() != 4 || m_shape[2] <= 0 || m_shape[3] <= 0) {
            res.error = "Forma de salida inesperada en MobileSAM decoder.";
            return res;
        }
        const int num_masks = static_cast<int>(m_shape[1]);
        const int MH = static_cast<int>(m_shape[2]);
        const int MW = static_cast<int>(m_shape[3]);

        int best_m = 0;
        if (iou_out_idx >= 0) {
            const float* ious = dec_outs[static_cast<std::size_t>(iou_out_idx)].GetTensorData<float>();
            float best_iou = ious[0];
            for (int m = 1; m < num_masks; ++m) {
                if (ious[m] > best_iou) {
                    best_iou = ious[m];
                    best_m = m;
                }
            }
            res.iou_score = best_iou;
        }

        const float* mask_logits = dec_outs[static_cast<std::size_t>(mask_out_idx)].GetTensorData<float>() +
                                   static_cast<std::size_t>(best_m) * static_cast<std::size_t>(MH) * static_cast<std::size_t>(MW);

        res.pixel_indices.reserve(static_cast<std::size_t>(mask_w) * static_cast<std::size_t>(mask_h) / 6u);
        if (MH == mask_h && MW == mask_w) {
            const std::size_t N = static_cast<std::size_t>(mask_w) * static_cast<std::size_t>(mask_h);
            for (std::size_t i = 0; i < N; ++i) {
                if (mask_logits[i] > 0.0f) res.pixel_indices.push_back(i);
            }
        } else {
            for (int y = 0; y < mask_h; ++y) {
                const int sy = std::min(MH - 1, (y * MH) / mask_h);
                for (int x = 0; x < mask_w; ++x) {
                    const int sx = std::min(MW - 1, (x * MW) / mask_w);
                    if (mask_logits[static_cast<std::size_t>(sy) * static_cast<std::size_t>(MW) + static_cast<std::size_t>(sx)] > 0.0f) {
                        res.pixel_indices.push_back(static_cast<std::size_t>(y) * static_cast<std::size_t>(mask_w) +
                                                    static_cast<std::size_t>(x));
                    }
                }
            }
        }

        res.ok = true;
        res.backend_name = impl_->sam_provider_name;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    } catch (const std::exception& ex) {
        res.error = std::string("MobileSAM fallo: ") + ex.what();
        return res;
    }
#endif
}

void AiVisionEngine::clear_sam_cache() {
#if defined(OBSERVE_HAS_ONNXRUNTIME)
    std::lock_guard<std::mutex> lk(impl_->mtx);
    impl_->cached_sam_photo_id.clear();
    impl_->cached_sam_embedding.clear();
    impl_->cached_sam_emb_shape.clear();
#endif
}

AiDepthResult AiVisionEngine::estimate_depth_rgb_f32(const float* rgb01,
                                                     int img_w,
                                                     int img_h,
                                                     int out_w,
                                                     int out_h) {
    AiDepthResult res;
    if (!rgb01 || img_w <= 2 || img_h <= 2 || out_w <= 2 || out_h <= 2) {
        res.error = "Imagen invalida para estimacion de profundidad IA.";
        return res;
    }

#if !defined(OBSERVE_HAS_ONNXRUNTIME)
    res.error = "ONNX Runtime no compilado.";
    return res;
#else
    std::lock_guard<std::mutex> lk(impl_->mtx);
    std::string load_err;
    if (!impl_->ensure_depth_session_locked(&load_err)) {
        res.error = load_err;
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        // Choose network input size (multiples of 14 for DINOv2 ViT-S; preserve aspect ratio if dynamic)
        int in_w = impl_->depth_fixed_w;
        int in_h = impl_->depth_fixed_h;
        if (impl_->depth_dynamic_hw) {
            constexpr int kTargetLong = 420; // Multiple of 14: 2.3x faster ViT attention while matching MVS working res
            const float sc = static_cast<float>(kTargetLong) / static_cast<float>(std::max(img_w, img_h));
            auto round14 = [](float v) noexcept -> int {
                const int r = static_cast<int>(std::round(v / 14.0f)) * 14;
                return std::clamp(r, 140, 420);
            };
            in_w = round14(static_cast<float>(img_w) * sc);
            in_h = round14(static_cast<float>(img_h) * sc);
        }

        constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
        constexpr float kStd[3]  = {0.229f, 0.224f, 0.225f};

        auto run_once = [&](int rw, int rh) -> std::vector<Ort::Value> {
            const std::size_t plane = static_cast<std::size_t>(rw) * static_cast<std::size_t>(rh);
            std::vector<float> input_tensor(3u * plane);
            for (int y = 0; y < rh; ++y) {
                const float fy = (static_cast<float>(y) + 0.5f) * static_cast<float>(img_h) / static_cast<float>(rh) - 0.5f;
                for (int x = 0; x < rw; ++x) {
                    const float fx = (static_cast<float>(x) + 0.5f) * static_cast<float>(img_w) / static_cast<float>(rw) - 0.5f;
                    float r = 0.0f, g = 0.0f, b = 0.0f;
                    sample_rgb_f32_bilinear(rgb01, img_w, img_h, fx, fy, r, g, b);
                    const std::size_t idx = static_cast<std::size_t>(y) * static_cast<std::size_t>(rw) + static_cast<std::size_t>(x);
                    input_tensor[0u * plane + idx] = (std::clamp(r, 0.0f, 1.0f) - kMean[0]) / kStd[0];
                    input_tensor[1u * plane + idx] = (std::clamp(g, 0.0f, 1.0f) - kMean[1]) / kStd[1];
                    input_tensor[2u * plane + idx] = (std::clamp(b, 0.0f, 1.0f) - kMean[2]) / kStd[2];
                }
            }

            const std::array<int64_t, 4> nchw_shape = {1, 3, rh, rw};
            Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value in_val = Ort::Value::CreateTensor<float>(
                mem, input_tensor.data(), input_tensor.size(), nchw_shape.data(), nchw_shape.size());

            const char* in_names[1] = {impl_->depth_input_name.c_str()};
            const char* out_names[1] = {impl_->depth_output_name.c_str()};
            return impl_->depth_sess->Run(Ort::RunOptions{nullptr}, in_names, &in_val, 1, out_names, 1);
        };

        std::vector<Ort::Value> outputs;
        try {
            outputs = run_once(in_w, in_h);
        } catch (...) {
            // Fallback to canonical 518x518 if dynamic aspect ratio is unsupported by this ONNX export/EP
            if (in_w != 518 || in_h != 518) {
                impl_->depth_dynamic_hw = false;
                impl_->depth_fixed_w = 518;
                impl_->depth_fixed_h = 518;
                in_w = 518;
                in_h = 518;
                outputs = run_once(in_w, in_h);
            } else {
                throw;
            }
        }

        auto extract_hw_and_validate = [&](const Ort::Value& out_tensor, int& oh, int& ow,
                                           float& mn, float& mx, bool& bad) -> const float* {
            const auto out_info = out_tensor.GetTensorTypeAndShapeInfo();
            const auto sh = out_info.GetShape();
            if (sh.size() == 3 && sh[1] > 0 && sh[2] > 0) {
                oh = static_cast<int>(sh[1]);
                ow = static_cast<int>(sh[2]);
            } else if (sh.size() == 4 && sh[2] > 0 && sh[3] > 0) {
                oh = static_cast<int>(sh[2]);
                ow = static_cast<int>(sh[3]);
            } else {
                bad = true;
                return nullptr;
            }
            const float* ptr = out_tensor.GetTensorData<float>();
            const std::size_t n = static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow);
            mn = 1e30f;
            mx = -1e30f;
            bad = false;
            for (std::size_t i = 0; i < n; ++i) {
                const float v = ptr[i];
                if (!std::isfinite(v)) { bad = true; break; }
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            if (!bad && (mx - mn) < 1e-5f) bad = true;
            return ptr;
        };

        int net_h = 0, net_w = 0;
        float mn = 0.0f, mx = 0.0f;
        bool out_bad = false;
        const float* net_ptr = extract_hw_and_validate(outputs[0], net_h, net_w, mn, mx, out_bad);

        // Guard against DirectML numerical NaN / collapsed disparity on certain DX12 GPUs -> auto-fallback to CPU ONNX
        if (out_bad && impl_->depth_provider_name == "DirectML GPU") {
            std::string cpu_err;
            auto cpu_sess = impl_->create_session_with_dml_fallback(
                impl_->models_dir / kDepthModelFilename, impl_->depth_provider_name, &cpu_err, false);
            if (cpu_sess) {
                impl_->depth_sess = std::move(cpu_sess);
                outputs = run_once(in_w, in_h);
                net_ptr = extract_hw_and_validate(outputs[0], net_h, net_w, mn, mx, out_bad);
            }
        }

        if (out_bad || !net_ptr || net_w <= 2 || net_h <= 2) {
            res.error = "Salida numerica invalida de Depth Anything V2.";
            return res;
        }

        // Bilinearly resample predicted relative inverse depth to (out_w x out_h)
        res.width = out_w;
        res.height = out_h;
        res.rel_inv_depth.resize(static_cast<std::size_t>(out_w) * static_cast<std::size_t>(out_h));
        for (int y = 0; y < out_h; ++y) {
            const float fy = std::clamp(
                (static_cast<float>(y) + 0.5f) * static_cast<float>(net_h) / static_cast<float>(out_h) - 0.5f,
                0.0f, static_cast<float>(net_h - 1));
            const int y0 = static_cast<int>(fy);
            const int y1 = std::min(net_h - 1, y0 + 1);
            const float ty = fy - static_cast<float>(y0);
            const std::size_t r0 = static_cast<std::size_t>(y0) * static_cast<std::size_t>(net_w);
            const std::size_t r1 = static_cast<std::size_t>(y1) * static_cast<std::size_t>(net_w);
            const std::size_t dst_row = static_cast<std::size_t>(y) * static_cast<std::size_t>(out_w);
            for (int x = 0; x < out_w; ++x) {
                const float fx = std::clamp(
                    (static_cast<float>(x) + 0.5f) * static_cast<float>(net_w) / static_cast<float>(out_w) - 0.5f,
                    0.0f, static_cast<float>(net_w - 1));
                const int x0 = static_cast<int>(fx);
                const int x1 = std::min(net_w - 1, x0 + 1);
                const float tx = fx - static_cast<float>(x0);
                const float top = net_ptr[r0 + static_cast<std::size_t>(x0)] * (1.0f - tx) +
                                  net_ptr[r0 + static_cast<std::size_t>(x1)] * tx;
                const float bot = net_ptr[r1 + static_cast<std::size_t>(x0)] * (1.0f - tx) +
                                  net_ptr[r1 + static_cast<std::size_t>(x1)] * tx;
                res.rel_inv_depth[dst_row + static_cast<std::size_t>(x)] = top * (1.0f - ty) + bot * ty;
            }
        }

        res.min_val = mn;
        res.max_val = mx;
        res.ok = true;
        res.backend_name = impl_->depth_provider_name;
        res.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    } catch (const std::exception& ex) {
        res.error = std::string("Depth Anything V2 fallo: ") + ex.what();
        return res;
    }
#endif
}

AiDepthResult AiVisionEngine::estimate_depth_rgba(const unsigned char* rgba,
                                                  int img_w,
                                                  int img_h,
                                                  int out_w,
                                                  int out_h) {
    if (!rgba || img_w <= 2 || img_h <= 2) {
        AiDepthResult bad;
        bad.error = "Buffer RGBA invalido para estimacion de profundidad IA.";
        return bad;
    }
    const std::size_t n = static_cast<std::size_t>(img_w) * static_cast<std::size_t>(img_h);
    std::vector<float> rgb01(n * 3u);
    for (std::size_t i = 0; i < n; ++i) {
        rgb01[i * 3u + 0u] = static_cast<float>(rgba[i * 4u + 0u]) / 255.0f;
        rgb01[i * 3u + 1u] = static_cast<float>(rgba[i * 4u + 1u]) / 255.0f;
        rgb01[i * 3u + 2u] = static_cast<float>(rgba[i * 4u + 2u]) / 255.0f;
    }
    return estimate_depth_rgb_f32(rgb01.data(), img_w, img_h, out_w, out_h);
}

std::string AiVisionEngine::inspect_loaded_models_report() {
    std::ostringstream oss;
#if !defined(OBSERVE_HAS_ONNXRUNTIME)
    oss << "ONNX Runtime not enabled.";
    return oss.str();
#else
    std::lock_guard<std::mutex> lk(impl_->mtx);
    Ort::AllocatorWithDefaultOptions alloc;
    auto dump = [&](const char* label, Ort::Session* s) {
        if (!s) {
            oss << label << ": NOT LOADED\n";
            return;
        }
        oss << label << ": inputs=" << s->GetInputCount() << " outputs=" << s->GetOutputCount() << "\n";
        for (std::size_t i = 0; i < s->GetInputCount(); ++i) {
            auto nm = s->GetInputNameAllocated(i, alloc);
            auto ti = s->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo();
            auto sh = ti.GetShape();
            oss << "  IN[" << i << "] " << nm.get() << " dtype=" << static_cast<int>(ti.GetElementType()) << " shape=[";
            for (std::size_t k = 0; k < sh.size(); ++k) oss << (k ? "," : "") << sh[k];
            oss << "]\n";
        }
        for (std::size_t i = 0; i < s->GetOutputCount(); ++i) {
            auto nm = s->GetOutputNameAllocated(i, alloc);
            auto sh = s->GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
            oss << "  OUT[" << i << "] " << nm.get() << " shape=[";
            for (std::size_t k = 0; k < sh.size(); ++k) oss << (k ? "," : "") << sh[k];
            oss << "]\n";
        }
    };
    std::string err;
    (void)impl_->ensure_scene_session_locked(&err);
    (void)impl_->ensure_sam_sessions_locked(&err);
    (void)impl_->ensure_depth_session_locked(&err);
    oss << "Provider: " << impl_->active_provider << "\n";
    dump("ADE20K Scene", impl_->scene_sess.get());
    dump("MobileSAM Encoder", impl_->sam_enc_sess.get());
    dump("MobileSAM Decoder", impl_->sam_dec_sess.get());
    dump("Depth Anything V2 Small", impl_->depth_sess.get());
    return oss.str();
#endif
}

} // namespace observe::app

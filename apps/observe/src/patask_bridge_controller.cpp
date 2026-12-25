#include "patask_bridge_controller.hpp"

#include "observe/core/path_utf8.hpp"
#include "observe/core/pipeline.hpp"
#include "observe/core/serialization.hpp"

#if defined(OBSERVE_HAS_PATASK_SDK)
#include <patask_bridge_core.hpp>
#endif

#include <rapidjson/document.h>
#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dpapi.h>
#include <shellapi.h>
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <thread>

namespace observe::app {

namespace {

using namespace observe::core;

bool is_safe_command_id(const std::string& id) {
    if (id.empty() || id.size() > 128) return false;
    for (unsigned char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

std::string json_stringify(const rapidjson::Value& v) {
    rapidjson::StringBuffer sb;
    rapidjson::Writer<rapidjson::StringBuffer> w(sb);
    v.Accept(w);
    return sb.GetString();
}

std::string get_computer_name_utf8() {
#ifdef _WIN32
    wchar_t buf[256]{};
    DWORD len = 256;
    if (GetComputerNameW(buf, &len) && len > 0) {
        int needed = WideCharToMultiByte(CP_UTF8, 0, buf, static_cast<int>(len), nullptr, 0, nullptr, nullptr);
        if (needed > 0) {
            std::string out(static_cast<std::size_t>(needed), '\0');
            WideCharToMultiByte(CP_UTF8, 0, buf, static_cast<int>(len), out.data(), needed, nullptr, nullptr);
            return out;
        }
    }
#endif
    return "Observe-Workstation";
}

std::filesystem::path get_patask_config_path() {
#ifdef _WIN32
    wchar_t appdata[MAX_PATH]{};
    const DWORD n = GetEnvironmentVariableW(L"APPDATA", appdata, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        return std::filesystem::path(appdata) / L"Observe" / L"patask_bridge.json";
    }
#endif
    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path(ec);
    return tmp / "Observe" / "patask_bridge.json";
}

#ifdef _WIN32
std::string base64_encode_bytes(const unsigned char* data, std::size_t len) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    int val = 0;
    int valb = -6;
    for (std::size_t i = 0; i < len; ++i) {
        val = (val << 8) + data[i];
        valb += 8;
        while (valb >= 0) {
            out.push_back(kTbl[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) out.push_back(kTbl[((val << 8) >> (valb + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

std::vector<unsigned char> base64_decode_bytes(const std::string& in) {
    std::vector<int> T(256, -1);
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) T[static_cast<unsigned char>(kTbl[i])] = i;
    std::vector<unsigned char> out;
    int val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (T[c] == -1) break;
        val = (val << 6) + T[c];
        valb += 6;
        if (valb >= 0) {
            out.push_back(static_cast<unsigned char>((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

// Fail-closed Windows DPAPI token protection loaded strictly from System32
std::string protect_token_dpapi(const std::string& plain) {
    if (plain.empty()) return {};
    using CryptProtectFn = BOOL(WINAPI*)(DATA_BLOB*, LPCWSTR, DATA_BLOB*, PVOID, CRYPTPROTECT_PROMPTSTRUCT*, DWORD, DATA_BLOB*);
    HMODULE hCrypt = LoadLibraryExW(L"Crypt32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!hCrypt) return {};
    auto fn = reinterpret_cast<CryptProtectFn>(GetProcAddress(hCrypt, "CryptProtectData"));
    std::string result;
    if (fn) {
        DATA_BLOB in_blob{};
        in_blob.pbData = reinterpret_cast<BYTE*>(const_cast<char*>(plain.data()));
        in_blob.cbData = static_cast<DWORD>(plain.size());
        DATA_BLOB out_blob{};
        if (fn(&in_blob, L"ObservePaTaskToken", nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out_blob) &&
            out_blob.pbData) {
            result = "dpapi:" + base64_encode_bytes(out_blob.pbData, out_blob.cbData);
            LocalFree(out_blob.pbData);
        }
    }
    FreeLibrary(hCrypt);
    return result;
}

std::string unprotect_token_dpapi(const std::string& stored) {
    if (stored.rfind("dpapi:", 0) != 0) return {};
    const auto bytes = base64_decode_bytes(stored.substr(6));
    if (bytes.empty()) return {};
    using CryptUnprotectFn = BOOL(WINAPI*)(DATA_BLOB*, LPWSTR*, DATA_BLOB*, PVOID, CRYPTPROTECT_PROMPTSTRUCT*, DWORD, DATA_BLOB*);
    HMODULE hCrypt = LoadLibraryExW(L"Crypt32.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!hCrypt) return {};
    auto fn = reinterpret_cast<CryptUnprotectFn>(GetProcAddress(hCrypt, "CryptUnprotectData"));
    std::string plain;
    if (fn) {
        DATA_BLOB in_blob{};
        in_blob.pbData = const_cast<BYTE*>(bytes.data());
        in_blob.cbData = static_cast<DWORD>(bytes.size());
        DATA_BLOB out_blob{};
        if (fn(&in_blob, nullptr, nullptr, nullptr, nullptr, CRYPTPROTECT_UI_FORBIDDEN, &out_blob) &&
            out_blob.pbData) {
            plain.assign(reinterpret_cast<const char*>(out_blob.pbData), out_blob.cbData);
            SecureZeroMemory(out_blob.pbData, out_blob.cbData);
            LocalFree(out_blob.pbData);
        }
    }
    FreeLibrary(hCrypt);
    return plain;
}

void open_url_in_browser(const std::string& url) {
    if (url.empty()) return;
    int needed = MultiByteToWideChar(CP_UTF8, 0, url.data(), static_cast<int>(url.size()), nullptr, 0);
    if (needed <= 0) return;
    std::wstring wurl(static_cast<std::size_t>(needed), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, url.data(), static_cast<int>(url.size()), wurl.data(), needed);
    ShellExecuteW(nullptr, L"open", wurl.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
}
#else
std::string protect_token_dpapi(const std::string&) { return {}; }
std::string unprotect_token_dpapi(const std::string&) { return {}; }
void open_url_in_browser(const std::string&) {}
#endif

} // namespace

#if defined(OBSERVE_HAS_PATASK_SDK)

struct ObservePataskBridge::Impl {
    struct IncomingCommand {
        std::string cmd_id;
        std::string action;
        std::string params_json;
        std::shared_ptr<std::mutex> done_mtx = std::make_shared<std::mutex>();
        std::shared_ptr<std::condition_variable> done_cv = std::make_shared<std::condition_variable>();
        bool completed = false;
        patask::core::CommandResult result;
    };

    struct PendingUpload {
        std::string filename;
        std::string bytes;
        std::string kind;
        std::string content_type;
    };

    mutable std::mutex state_mtx;
    std::condition_variable wake_cv;
    std::thread worker;
    bool running = false;
    bool stopping = false;

    PataskConnState conn_state = PataskConnState::Disconnected;
    std::string status_text = "Desconectado";
    std::string api_base_url = "https://api.patask.app";
    std::string control_mode = "assisted";
    bool pairing_requested = false;
    bool disconnect_requested = false;
    std::string pending_device_code;
    std::string pending_user_code;
    std::string pending_verify_url;
    std::int64_t pairing_expires_ms = 0;

    // Last /poll response body captured by transport interceptor on worker thread
    std::string last_poll_body;

    // Cross-thread incoming command queue (worker -> main UI thread)
    std::mutex cmd_mtx;
    std::deque<std::shared_ptr<IncomingCommand>> incoming_cmds;

    // Pending async artifact uploads (main UI thread -> worker)
    std::deque<PendingUpload> pending_uploads;

    // Active execution context bound briefly during main-thread command dispatch
    Project* active_project = nullptr;
    std::size_t active_group_idx = 0;
    double active_blur_threshold = kDefaultBlurThreshold;
    const std::function<void(const std::string&)>* active_log_fn = nullptr;
    bool* active_mutated_flag = nullptr;
    std::function<bool(bool)> sfm_trigger_cb;
    ActionCallbacks action_cbs;

    std::unique_ptr<patask::core::Client> client;

    Impl() {
        load_persisted_config();
        rebuild_client_locked();
    }

    ~Impl() {
        stop();
    }

    void rebuild_client_locked() {
        patask::core::Config cfg;
        cfg.toolName = "Observe";
        cfg.toolVersion = "1.4.0";
        cfg.toolKind = "3d";
        cfg.hostName = "Observe Desktop";
        cfg.deviceName = get_computer_name_utf8();
        cfg.apiBaseUrl = api_base_url;
        cfg.apiPrefix = "/api/bridge";
        cfg.controlMode = control_mode;

        std::string prev_tok = client ? client->getSessionToken() : std::string{};
        client = std::make_unique<patask::core::Client>(cfg, [this](const std::string& fullUrl,
                                                                    const std::string& jsonBody,
                                                                    const std::string& bearerToken,
                                                                    int timeoutMs) -> patask::core::HttpResponse {
#ifdef _WIN32
            auto resp = patask::core::detail::defaultWinHttpPost(fullUrl, jsonBody, bearerToken, timeoutMs);
#else
            (void)fullUrl; (void)jsonBody; (void)bearerToken; (void)timeoutMs;
            patask::core::HttpResponse resp{};
#endif
            if (fullUrl.find("/poll") != std::string::npos && fullUrl.find("/pair/poll") == std::string::npos) {
                last_poll_body = resp.body;
            }
            return resp;
        });

        if (!prev_tok.empty()) {
            client->setSessionToken(prev_tok);
        }
        register_observe_commands_locked();
    }

    void register_observe_commands_locked() {
        // 1. scene.summary (read-only)
        client->registerCommand(
            {"scene.summary", "Resumen de Escena Observe",
             "Devuelve el estado del proyecto actual, grupos, fotos, borrosidad y Guías 3D con ID.",
             false, {}},
            [this](const std::string&) -> patask::core::CommandResult {
                if (!active_project) return patask::core::CommandResult::failure("No active project.");
                rapidjson::Document d(rapidjson::kObjectType);
                auto& a = d.GetAllocator();
                d.AddMember("project_name", rapidjson::Value(active_project->name.c_str(), a), a);
                d.AddMember("default_unassigned_class",
                            rapidjson::Value(std::string(to_string(active_project->default_unassigned_class)).c_str(), a), a);
                d.AddMember("photo_count", static_cast<std::uint64_t>(active_project->photos.size()), a);
                d.AddMember("group_count", static_cast<std::uint64_t>(active_project->groups.size()), a);
                d.AddMember("instance_count", static_cast<std::uint64_t>(active_project->instances.size()), a);

                std::uint64_t blurry_cnt = 0, excluded_cnt = 0, prior_cnt = 0, reviewed_cnt = 0;
                for (const auto& ph : active_project->photos) {
                    if (ph.sharpness_score >= 0.0 && ph.sharpness_score < active_blur_threshold) ++blurry_cnt;
                    if (ph.excluded_blurry) ++excluded_cnt;
                    if (ph.prior_pose.has_value()) ++prior_cnt;
                    if (ph.mask_review_state == MaskReviewState::Reviewed) ++reviewed_cnt;
                }
                d.AddMember("blurry_count", blurry_cnt, a);
                d.AddMember("excluded_blurry_count", excluded_cnt, a);
                d.AddMember("photos_with_prior", prior_cnt, a);
                d.AddMember("reviewed_masks", reviewed_cnt, a);

                rapidjson::Value guides_arr(rapidjson::kArrayType);
                if (!active_project->groups.empty()) {
                    const auto& g = active_project->groups[active_group_idx % active_project->groups.size()];
                    d.AddMember("active_group_id", rapidjson::Value(g.id.c_str(), a), a);
                    d.AddMember("active_group_name", rapidjson::Value(g.name.c_str(), a), a);
                    for (const auto& gd : g.environment.guide_objects) {
                        rapidjson::Value go(rapidjson::kObjectType);
                        go.AddMember("id", rapidjson::Value(gd.id.c_str(), a), a);
                        go.AddMember("name", rapidjson::Value(gd.name.c_str(), a), a);
                        go.AddMember("instance_id", rapidjson::Value(gd.instance_id.c_str(), a), a);
                        go.AddMember("shape", rapidjson::Value(std::string(to_string(gd.shape)).c_str(), a), a);
                        go.AddMember("exact_metric_scale", gd.exact_metric_scale, a);
                        rapidjson::Value pos(rapidjson::kArrayType);
                        pos.PushBack(gd.transform.position.x, a).PushBack(gd.transform.position.y, a).PushBack(gd.transform.position.z, a);
                        go.AddMember("position", pos, a);
                        rapidjson::Value scl(rapidjson::kArrayType);
                        scl.PushBack(gd.transform.scale.x, a).PushBack(gd.transform.scale.y, a).PushBack(gd.transform.scale.z, a);
                        go.AddMember("scale", scl, a);
                        guides_arr.PushBack(go, a);
                    }
                }
                d.AddMember("guides_3d", guides_arr, a);
                return patask::core::CommandResult::success(json_stringify(d));
            });

        // 2. photos.list (read-only)
        client->registerCommand(
            {"photos.list", "Listar Fotos del Grupo",
             "Lista las fotos del grupo activo con nitidez, exclusión, prior y estado de máscara.",
             false, {{"limit", "number", "Máximo de fotos a devolver (por defecto 50)", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!active_project || active_project->groups.empty()) {
                    return patask::core::CommandResult::failure("No active group.");
                }
                int limit = 50;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject() &&
                    pd.HasMember("limit") && pd["limit"].IsInt()) {
                    limit = std::clamp(pd["limit"].GetInt(), 1, 500);
                }

                const auto& g = active_project->groups[active_group_idx % active_project->groups.size()];
                rapidjson::Document d(rapidjson::kObjectType);
                auto& a = d.GetAllocator();
                rapidjson::Value arr(rapidjson::kArrayType);
                int count = 0;
                for (const auto& pid : g.photo_ids) {
                    if (count >= limit) break;
                    if (const Photo* ph = active_project->find_photo(pid)) {
                        rapidjson::Value po(rapidjson::kObjectType);
                        po.AddMember("id", rapidjson::Value(ph->id.c_str(), a), a);
                        po.AddMember("name", rapidjson::Value(ph->name.c_str(), a), a);
                        po.AddMember("sharpness", ph->sharpness_score, a);
                        po.AddMember("excluded_blurry", ph->excluded_blurry, a);
                        po.AddMember("has_prior", ph->prior_pose.has_value(), a);
                        po.AddMember("mask_review_state", rapidjson::Value(std::string(to_string(ph->mask_review_state)).c_str(), a), a);
                        arr.PushBack(po, a);
                        ++count;
                    }
                }
                d.AddMember("total_in_group", static_cast<std::uint64_t>(g.photo_ids.size()), a);
                d.AddMember("photos", arr, a);
                return patask::core::CommandResult::success(json_stringify(d));
            });

        // 3. photos.exclude_blurry (mutating)
        client->registerCommand(
            {"photos.exclude_blurry", "Excluir Fotos Borrosas",
             "Marca excluded_blurry=true en las fotos analizadas cuya nitidez sea inferior al umbral.",
             true, {{"threshold", "number", "Umbral de varianza Laplaciana (por defecto 80)", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!active_project) return patask::core::CommandResult::failure("No active project.");
                double thresh = active_blur_threshold;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject() &&
                    pd.HasMember("threshold") && pd["threshold"].IsNumber()) {
                    thresh = std::clamp(pd["threshold"].GetDouble(), 1.0, 2000.0);
                }
                std::size_t excluded = 0;
                for (auto& ph : active_project->photos) {
                    if (ph.sharpness_score >= 0.0 && ph.sharpness_score < thresh && !ph.excluded_blurry) {
                        ph.excluded_blurry = true;
                        ++excluded;
                    }
                }
                if (excluded > 0 && active_mutated_flag) *active_mutated_flag = true;
                if (active_log_fn && *active_log_fn) {
                    (*active_log_fn)("[PaTask] Excluidas " + std::to_string(excluded) + " fotos borrosas (< " + std::to_string(static_cast<int>(thresh)) + ")");
                }
                return patask::core::CommandResult::success("{\"excluded_count\":" + std::to_string(excluded) + "}");
            });

        // 4. photo.set_prior_pose (mutating, Rule R-03 safe: AiSuggested cannot overwrite Manual/AiVerified)
        client->registerCommand(
            {"photo.set_prior_pose", "Sugerir Pose Previa de Foto (R-03)",
             "Propone una pose prior (Provenance::AiSuggested) para una foto sin sobrescribir trabajo Manual.",
             true,
             {{"photo_id", "string", "ID de la foto", true},
              {"position", "array", "[x, y, z] en metros", true},
              {"look_at", "array", "[tx, ty, tz] punto objetivo en metros", false},
              {"confidence", "number", "Confianza [0..1]", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!active_project) return patask::core::CommandResult::failure("No active project.");
                rapidjson::Document pd;
                if (pd.Parse(params_json.c_str()).HasParseError() || !pd.IsObject()) {
                    return patask::core::CommandResult::failure("Invalid JSON params.");
                }
                if (!pd.HasMember("photo_id") || !pd["photo_id"].IsString()) {
                    return patask::core::CommandResult::failure("photo_id is required.");
                }
                Photo* ph = active_project->find_photo(pd["photo_id"].GetString());
                if (!ph) return patask::core::CommandResult::failure("Photo not found.");
                if (!pd.HasMember("position") || !pd["position"].IsArray() || pd["position"].Size() != 3 ||
                    !pd["position"][0].IsNumber() || !pd["position"][1].IsNumber() || !pd["position"][2].IsNumber()) {
                    return patask::core::CommandResult::failure("position [x,y,z] is required.");
                }
                const glm::dvec3 eye(pd["position"][0].GetDouble(), pd["position"][1].GetDouble(), pd["position"][2].GetDouble());
                glm::dvec3 tgt(0.0, 1.0, 0.0);
                if (pd.HasMember("look_at") && pd["look_at"].IsArray() && pd["look_at"].Size() == 3 &&
                    pd["look_at"][0].IsNumber() && pd["look_at"][1].IsNumber() && pd["look_at"][2].IsNumber()) {
                    tgt = {pd["look_at"][0].GetDouble(), pd["look_at"][1].GetDouble(), pd["look_at"][2].GetDouble()};
                }
                const double conf = (pd.HasMember("confidence") && pd["confidence"].IsNumber())
                    ? std::clamp(pd["confidence"].GetDouble(), 0.0, 1.0) : 0.7;

                const CameraPose pose = CameraPose::look_at(eye, tgt, Provenance::AiSuggested, conf);
                if (!ph->set_prior_pose_safe(pose)) {
                    return patask::core::CommandResult::failure("Blocked by Brain Rule R-03: existing Manual/AiVerified prior cannot be overwritten by AI.");
                }
                if (active_mutated_flag) *active_mutated_flag = true;
                if (active_log_fn && *active_log_fn) {
                    (*active_log_fn)("[PaTask] Pose prior IA sugerida para " + ph->name);
                }
                return patask::core::CommandResult::success("{\"applied\":true,\"provenance\":\"AiSuggested\"}");
            });

        // 5. guide.create (mutating)
        client->registerCommand(
            {"guide.create", "Crear Guía 3D con ID",
             "Crea una primitiva guía 3D no destructiva (Box/Plane/Cylinder) vinculada a un InstanceId.",
             true,
             {{"name", "string", "Nombre de la guía (ej. Mesa PC)", true},
              {"instance_id", "string", "InstanceId (ej. mesa-pc)", true},
              {"shape", "string", "Box | Plane | Cylinder", false},
              {"position", "array", "[x, y, z] en metros", false},
              {"scale", "array", "[sx, sy, sz] dimensiones en metros", false},
              {"exact_metric_scale", "boolean", "Fija escala métrica exacta", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!active_project || active_project->groups.empty()) {
                    return patask::core::CommandResult::failure("No active group.");
                }
                rapidjson::Document pd;
                if (pd.Parse(params_json.c_str()).HasParseError() || !pd.IsObject()) {
                    return patask::core::CommandResult::failure("Invalid JSON params.");
                }
                Group& g = active_project->groups[active_group_idx % active_project->groups.size()];
                ProxyGuideObject gd;
                gd.id = "guide-ai-" + std::to_string(g.environment.guide_objects.size() + 1) + "-" +
                        std::to_string(static_cast<std::uint64_t>(patask::core::detail::nowMs() % 100000));
                gd.name = (pd.HasMember("name") && pd["name"].IsString()) ? pd["name"].GetString() : "Guía IA";
                gd.instance_id = (pd.HasMember("instance_id") && pd["instance_id"].IsString()) ? pd["instance_id"].GetString() : gd.id;
                if (pd.HasMember("shape") && pd["shape"].IsString()) {
                    if (auto sh = proxy_guide_shape_from_string(pd["shape"].GetString())) gd.shape = *sh;
                }
                if (pd.HasMember("position") && pd["position"].IsArray() && pd["position"].Size() == 3 &&
                    pd["position"][0].IsNumber() && pd["position"][1].IsNumber() && pd["position"][2].IsNumber()) {
                    gd.transform.position = {pd["position"][0].GetDouble(), pd["position"][1].GetDouble(), pd["position"][2].GetDouble()};
                }
                if (pd.HasMember("scale") && pd["scale"].IsArray() && pd["scale"].Size() == 3 &&
                    pd["scale"][0].IsNumber() && pd["scale"][1].IsNumber() && pd["scale"][2].IsNumber()) {
                    gd.transform.scale = {
                        std::max(0.05, pd["scale"][0].GetDouble()),
                        std::max(0.05, pd["scale"][1].GetDouble()),
                        std::max(0.05, pd["scale"][2].GetDouble())};
                }
                if (pd.HasMember("exact_metric_scale") && pd["exact_metric_scale"].IsBool()) {
                    gd.exact_metric_scale = pd["exact_metric_scale"].GetBool();
                }
                gd.provenance = Provenance::AiSuggested;
                gd.color = default_color_for(SemanticClass::Identified);

                if (!gd.instance_id.empty() && !active_project->find_instance(gd.instance_id)) {
                    active_project->instances.push_back({gd.instance_id, gd.name, SemanticClass::Identified, gd.color, "Creada vía PaTask"});
                }
                const std::string created_id = gd.id;
                const std::string label = gd.name + " (#" + gd.instance_id + ")";
                g.environment.guide_objects.push_back(std::move(gd));
                active_project->mark_dependents_dirty(g.id);
                if (active_mutated_flag) *active_mutated_flag = true;
                if (active_log_fn && *active_log_fn) {
                    (*active_log_fn)("[PaTask] Guía 3D creada: " + label);
                }
                return patask::core::CommandResult::success("{\"guide_id\":\"" + patask::core::detail::jsonEscape(created_id) + "\"}");
            });

        // 6. project.set_default_class (mutating)
        client->registerCommand(
            {"project.set_default_class", "Cambiar Clase Base por Defecto",
             "Configura la clase semántica por defecto para píxeles 0 (ej. Static, Ground, Sky).",
             true, {{"semantic_class", "string", "Static | Ground | Sky | Tree | ...", true}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!active_project) return patask::core::CommandResult::failure("No active project.");
                rapidjson::Document pd;
                if (pd.Parse(params_json.c_str()).HasParseError() || !pd.IsObject() ||
                    !pd.HasMember("semantic_class") || !pd["semantic_class"].IsString()) {
                    return patask::core::CommandResult::failure("semantic_class is required.");
                }
                auto cls = semantic_class_from_string(pd["semantic_class"].GetString());
                if (!cls) return patask::core::CommandResult::failure("Unknown semantic_class.");
                active_project->default_unassigned_class = *cls;
                if (active_mutated_flag) *active_mutated_flag = true;
                if (active_log_fn && *active_log_fn) {
                    (*active_log_fn)("[PaTask] Clase base por defecto cambiada a " + std::string(to_string(*cls)));
                }
                return patask::core::CommandResult::success("{\"default_unassigned_class\":\"" + std::string(to_string(*cls)) + "\"}");
            });

        // 7. pipeline.validate (read-only)
        client->registerCommand(
            {"pipeline.validate", "Validar Semántica y Priors",
             "Ejecuta SemanticValidationStage sobre el grupo activo y devuelve el reporte.",
             false, {}},
            [this](const std::string&) -> patask::core::CommandResult {
                if (!active_project || active_project->groups.empty()) {
                    return patask::core::CommandResult::failure("No active group.");
                }
                PipelineRunner runner;
                runner.add_stage(std::make_unique<SemanticValidationStage>());
                PipelineContext ctx;
                ctx.project = active_project;
                ctx.target_group_id = active_project->groups[active_group_idx % active_project->groups.size()].id;
                const StageResult sr = runner.run(ctx);
                rapidjson::Document d(rapidjson::kObjectType);
                auto& a = d.GetAllocator();
                d.AddMember("success", sr.success, a);
                d.AddMember("message", rapidjson::Value(sr.message.c_str(), a), a);
                d.AddMember("photos_with_priors", static_cast<std::uint64_t>(ctx.photos_with_priors), a);
                d.AddMember("excluded_blurry_photos", static_cast<std::uint64_t>(ctx.excluded_blurry_photos), a);
                d.AddMember("valid_sfm_regions", static_cast<std::uint64_t>(ctx.valid_sfm_regions), a);
                d.AddMember("excluded_regions", static_cast<std::uint64_t>(ctx.excluded_regions), a);
                return patask::core::CommandResult::success(json_stringify(d));
            });

        // 8. pipeline.run_sfm (mutating: launches async background SfM reconstruction)
        client->registerCommand(
            {"pipeline.run_sfm", "Calcular Poses y Entorno (SfM)",
             "Inicia el motor SfM en segundo plano para colocar las fotos y reconstruir el entorno 3D.",
             true,
             {{"additive", "boolean", "Si true, usa modo aditivo (R-09) para solo fotos nuevas", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!sfm_trigger_cb) {
                    return patask::core::CommandResult::failure("SfM trigger not wired.");
                }
                bool additive = false;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject() &&
                    pd.HasMember("additive") && pd["additive"].IsBool()) {
                    additive = pd["additive"].GetBool();
                }
                const bool started = sfm_trigger_cb(additive);
                if (!started) {
                    return patask::core::CommandResult::failure("No se pudo iniciar SfM (ya en curso o faltan fotos activas).");
                }
                if (active_log_fn && *active_log_fn) {
                    (*active_log_fn)(std::string("[PaTask] SfM iniciado en segundo plano (") +
                                     (additive ? "aditivo" : "completo") + ").");
                }
                return patask::core::CommandResult::success(
                    std::string("{\"started\":true,\"additive\":") + (additive ? "true}" : "false}"));
            });

        // 9. project.new (mutating: creates a fresh clean project with an atomic group)
        client->registerCommand(
            {"project.new", "Nuevo Proyecto Observe",
             "Crea un proyecto vacío listo para importar fotos con EXIF y reconstruir.",
             true,
             {{"name", "string", "Nombre del proyecto", false},
              {"group_name", "string", "Nombre del grupo inicial", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.project_new) {
                    return patask::core::CommandResult::failure("project.new callback not wired.");
                }
                std::string pname = "Proyecto PaTask";
                std::string gname = "Grupo 1";
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject()) {
                    if (pd.HasMember("name") && pd["name"].IsString() && pd["name"].GetStringLength() > 0) {
                        pname = pd["name"].GetString();
                    }
                    if (pd.HasMember("group_name") && pd["group_name"].IsString() && pd["group_name"].GetStringLength() > 0) {
                        gname = pd["group_name"].GetString();
                    }
                }
                if (!action_cbs.project_new(pname, gname)) {
                    return patask::core::CommandResult::failure("No se pudo crear el proyecto (puede haber un cálculo en curso).");
                }
                if (active_mutated_flag) *active_mutated_flag = true;
                return patask::core::CommandResult::success(
                    "{\"created\":true,\"name\":\"" + patask::core::detail::jsonEscape(pname) + "\"}");
            });

        // 10. photos.import_folder (mutating: imports all images from a local directory with EXIF parsing)
        client->registerCommand(
            {"photos.import_folder", "Importar Carpeta de Fotos",
             "Importa todas las fotos (.jpg/.png) de una carpeta local leyendo EXIF y perfil de cámara.",
             true,
             {{"folder_path", "string", "Ruta absoluta de la carpeta con fotos", true}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.import_folder) {
                    return patask::core::CommandResult::failure("photos.import_folder callback not wired.");
                }
                rapidjson::Document pd;
                if (pd.Parse(params_json.c_str()).HasParseError() || !pd.IsObject() ||
                    !pd.HasMember("folder_path") || !pd["folder_path"].IsString()) {
                    return patask::core::CommandResult::failure("folder_path is required.");
                }
                const std::string folder = pd["folder_path"].GetString();
                const int imported = action_cbs.import_folder(folder);
                if (imported <= 0) {
                    return patask::core::CommandResult::failure("No se importaron imágenes desde la carpeta indicada.");
                }
                if (active_mutated_flag) *active_mutated_flag = true;
                return patask::core::CommandResult::success("{\"imported_count\":" + std::to_string(imported) + "}");
            });

        // 11. pipeline.run_mvs (mutating: launches async Semantic PatchMatch Dense MVS)
        client->registerCommand(
            {"pipeline.run_mvs", "Reconstruir Nube Densa (MVS)",
             "Inicia el motor MVS denso en segundo plano sobre las cámaras SfM calculadas.",
             true,
             {{"quality", "string", "fast | high | ultra (por defecto high)", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.run_mvs) {
                    return patask::core::CommandResult::failure("pipeline.run_mvs callback not wired.");
                }
                int preset = 1;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject() &&
                    pd.HasMember("quality") && pd["quality"].IsString()) {
                    const std::string q = pd["quality"].GetString();
                    if (q == "fast") preset = 0;
                    else if (q == "ultra") preset = 2;
                    else preset = 1;
                }
                if (!action_cbs.run_mvs(preset)) {
                    return patask::core::CommandResult::failure("No se pudo iniciar MVS denso (cálculo en curso o faltan poses SfM).");
                }
                return patask::core::CommandResult::success("{\"started\":true,\"quality_preset\":" + std::to_string(preset) + "}");
            });

        // 12. pipeline.run_mesh (mutating: launches async TSDF Colored 3D Mesh reconstruction)
        client->registerCommand(
            {"pipeline.run_mesh", "Generar Malla 3D (TSDF)",
             "Genera la malla 3D coloreada y suavizada desde la nube densa del grupo activo.",
             true,
             {{"grid_resolution", "number", "Resolución TSDF dispersa en vóxeles (96..384, por defecto 176)", false},
              {"taubin_iterations", "number", "Pasadas de suavizado Taubin (0..16, por defecto 8)", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.run_mesh) {
                    return patask::core::CommandResult::failure("pipeline.run_mesh callback not wired.");
                }
                int res = 176;
                int taubin = 8;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject()) {
                    if (pd.HasMember("grid_resolution") && pd["grid_resolution"].IsInt()) {
                        res = std::clamp(pd["grid_resolution"].GetInt(), 64, 384);
                    }
                    if (pd.HasMember("taubin_iterations") && pd["taubin_iterations"].IsInt()) {
                        taubin = std::clamp(pd["taubin_iterations"].GetInt(), 0, 16);
                    }
                }
                if (!action_cbs.run_mesh(res, taubin)) {
                    return patask::core::CommandResult::failure("No se pudo iniciar Malla 3D (cálculo en curso o faltan puntos 3D).");
                }
                return patask::core::CommandResult::success(
                    "{\"started\":true,\"grid_resolution\":" + std::to_string(res) + "}");
            });

        // 13. pipeline.run_texture (mutating: launches async UV Photographic Texture Atlas Baking)
        client->registerCommand(
            {"pipeline.run_texture", "Texturizar Malla 3D (Atlas UV)",
             "Proyecta las fotos calibradas sobre la malla 3D generando un atlas fotográfico PNG con UVs (R-05).",
             true,
             {{"atlas_size", "number", "Tamaño del atlas PNG en píxeles (1024, 2048 o 4096)", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.run_texture) {
                    return patask::core::CommandResult::failure("pipeline.run_texture callback not wired.");
                }
                int atlas_sz = 2048;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject() &&
                    pd.HasMember("atlas_size") && pd["atlas_size"].IsInt()) {
                    const int v = pd["atlas_size"].GetInt();
                    atlas_sz = (v <= 1024) ? 1024 : (v >= 4096 ? 4096 : 2048);
                }
                if (!action_cbs.run_texture(atlas_sz)) {
                    return patask::core::CommandResult::failure("No se pudo iniciar Textura UV (cálculo en curso, sin malla o sin cámaras SfM).");
                }
                return patask::core::CommandResult::success(
                    "{\"started\":true,\"atlas_size\":" + std::to_string(atlas_sz) + "}");
            });

        // 14. export.mesh (mutating: exports active group's reconstructed mesh to .glb, .obj+.mtl+.png or .ply)
        client->registerCommand(
            {"export.mesh", "Exportar Malla 3D (.GLB / .OBJ / .PLY)",
             "Exporta la malla 3D reconstruida del grupo activo a .glb (glTF 2.0 con textura embebida), .obj o .ply.",
             true,
             {{"out_path", "string", "Ruta absoluta de salida (.glb, .obj o .ply)", true}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.export_mesh) {
                    return patask::core::CommandResult::failure("export.mesh callback not wired.");
                }
                rapidjson::Document pd;
                if (pd.Parse(params_json.c_str()).HasParseError() || !pd.IsObject() ||
                    !pd.HasMember("out_path") || !pd["out_path"].IsString()) {
                    return patask::core::CommandResult::failure("out_path is required.");
                }
                const std::string op = pd["out_path"].GetString();
                if (!action_cbs.export_mesh(op)) {
                    return patask::core::CommandResult::failure("No se pudo exportar la malla 3D (verifica que exista una malla reconstruida).");
                }
                return patask::core::CommandResult::success(
                    "{\"exported\":true,\"path\":\"" + patask::core::detail::jsonEscape(op) + "\"}");
            });

        // 15. pipeline.extract_instance (mutating: extracts standalone #InstanceId submesh asynchronously)
        client->registerCommand(
            {"pipeline.extract_instance", "Extraer Sub-Malla de Objeto (#InstanceId)",
             "Aísla y reconstruye una sub-malla independiente para el objeto identificado por instance_id.",
             true,
             {{"instance_id", "string", "InstanceId del objeto (ej. mesa-pc)", true}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.extract_instance) {
                    return patask::core::CommandResult::failure("pipeline.extract_instance callback not wired.");
                }
                rapidjson::Document pd;
                if (pd.Parse(params_json.c_str()).HasParseError() || !pd.IsObject() ||
                    !pd.HasMember("instance_id") || !pd["instance_id"].IsString()) {
                    return patask::core::CommandResult::failure("instance_id is required.");
                }
                const std::string iid = pd["instance_id"].GetString();
                if (!action_cbs.extract_instance(iid)) {
                    return patask::core::CommandResult::failure("No se pudo iniciar la extracción de sub-malla #ID.");
                }
                return patask::core::CommandResult::success(
                    "{\"started\":true,\"instance_id\":\"" + patask::core::detail::jsonEscape(iid) + "\"}");
            });

        // 16. pipeline.decimate_mesh (mutating: Garland-Heckbert QEM mesh simplification preserving UVs/borders)
        client->registerCommand(
            {"pipeline.decimate_mesh", "Simplificar Malla 3D (QEM)",
             "Reduce la malla reconstruida al presupuesto de triángulos indicado preservando bordes y UVs.",
             true,
             {{"target_triangles", "number", "Número objetivo de triángulos (1000..250000, por defecto 40000)", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.decimate_mesh) {
                    return patask::core::CommandResult::failure("pipeline.decimate_mesh callback not wired.");
                }
                int target_tris = 40000;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject() &&
                    pd.HasMember("target_triangles") && pd["target_triangles"].IsInt()) {
                    target_tris = std::clamp(pd["target_triangles"].GetInt(), 500, 250000);
                }
                if (!action_cbs.decimate_mesh(target_tris)) {
                    return patask::core::CommandResult::failure("No se pudo simplificar la malla (cálculo en curso o sin malla).");
                }
                if (active_mutated_flag) *active_mutated_flag = true;
                return patask::core::CommandResult::success(
                    "{\"decimated\":true,\"target_triangles\":" + std::to_string(target_tris) + "}");
            });

        // 17. pipeline.auto_segment_group (mutating: async AI ADE20K pre-segmentation over all active photos, Rule R-03 safe)
        client->registerCommand(
            {"pipeline.auto_segment_group", "Auto-Segmentar Grupo (IA ADE20K)",
             "Ejecuta una pasada automática en segundo plano sobre todas las fotos del grupo (Personas, Vehículos, Árboles, Cielo, Suelo, Reflejos) respetando pintura manual (R-03).",
             true,
             {{"vehicles_as_intermittent", "boolean", "Si true, coches/motos -> Intermitente; si false -> Dinámico", false}}},
            [this](const std::string& params_json) -> patask::core::CommandResult {
                if (!action_cbs.auto_segment_group) {
                    return patask::core::CommandResult::failure("pipeline.auto_segment_group callback not wired.");
                }
                bool veh_inter = true;
                rapidjson::Document pd;
                if (!pd.Parse(params_json.c_str()).HasParseError() && pd.IsObject() &&
                    pd.HasMember("vehicles_as_intermittent") && pd["vehicles_as_intermittent"].IsBool()) {
                    veh_inter = pd["vehicles_as_intermittent"].GetBool();
                }
                if (!action_cbs.auto_segment_group(veh_inter)) {
                    return patask::core::CommandResult::failure("No se pudo iniciar la segmentación IA (cálculo en curso o sin fotos).");
                }
                return patask::core::CommandResult::success(
                    std::string("{\"started\":true,\"vehicles_as_intermittent\":") + (veh_inter ? "true}" : "false}"));
            });
    }

    void load_persisted_config() {
        const auto cfg_path = get_patask_config_path();
        std::ifstream ifs(cfg_path, std::ios::binary);
        if (!ifs.is_open()) return;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        rapidjson::Document doc;
        if (doc.Parse(oss.str().c_str()).HasParseError() || !doc.IsObject()) return;

        if (doc.HasMember("api_base_url") && doc["api_base_url"].IsString()) {
            const std::string u = doc["api_base_url"].GetString();
            if (patask::core::detail::isSafeBridgeUrl(u, false)) {
                api_base_url = patask::core::detail::trimTrailingSlashes(u);
            }
        }
        if (doc.HasMember("control_mode") && doc["control_mode"].IsString()) {
            const std::string m = doc["control_mode"].GetString();
            if (m == "suggest" || m == "assisted" || m == "autonomous") {
                control_mode = m;
            }
        }
        if (doc.HasMember("token_protected") && doc["token_protected"].IsString()) {
            const std::string tok = unprotect_token_dpapi(doc["token_protected"].GetString());
            if (patask::core::detail::isSafeBearerToken(tok)) {
                // Will be applied after client construction
                persisted_token_boot = tok;
            }
        }
    }

    std::string persisted_token_boot;

    void save_persisted_config_locked() {
        const auto cfg_path = get_patask_config_path();
        std::error_code ec;
        std::filesystem::create_directories(cfg_path.parent_path(), ec);

        rapidjson::Document d(rapidjson::kObjectType);
        auto& a = d.GetAllocator();
        d.AddMember("api_base_url", rapidjson::Value(api_base_url.c_str(), a), a);
        d.AddMember("control_mode", rapidjson::Value(control_mode.c_str(), a), a);
        const std::string tok = client ? client->getSessionToken() : std::string{};
        const std::string protected_tok = protect_token_dpapi(tok);
        d.AddMember("token_protected", rapidjson::Value(protected_tok.c_str(), a), a);

        std::filesystem::path tmp = cfg_path;
        tmp += ".tmp";
        {
            std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
            if (!ofs.is_open()) return;
            const std::string text = json_stringify(d);
            ofs.write(text.data(), static_cast<std::streamsize>(text.size()));
            if (!ofs.good()) return;
        }
        std::filesystem::rename(tmp, cfg_path, ec);
        if (ec) {
            std::filesystem::remove(cfg_path, ec);
            ec.clear();
            std::filesystem::rename(tmp, cfg_path, ec);
        }
    }

    void start() {
        std::lock_guard<std::mutex> lock(state_mtx);
        if (!persisted_token_boot.empty() && client) {
            client->setSessionToken(persisted_token_boot);
            patask::core::detail::scrubString(persisted_token_boot);
            conn_state = PataskConnState::Connected;
            status_text = "Reconectando...";
        }
        if (running) return;
        stopping = false;
        running = true;
        worker = std::thread([this]() { worker_loop(); });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(state_mtx);
            stopping = true;
        }
        wake_cv.notify_all();
        // Unblock any command waiting on UI thread
        {
            std::lock_guard<std::mutex> clk(cmd_mtx);
            for (auto& c : incoming_cmds) {
                std::lock_guard<std::mutex> dl(*c->done_mtx);
                c->completed = true;
                c->result = patask::core::CommandResult::failure("Observe shutting down");
                c->done_cv->notify_all();
            }
            incoming_cmds.clear();
        }
        if (worker.joinable()) {
            worker.join();
        }
        std::lock_guard<std::mutex> lock(state_mtx);
        running = false;
    }

    void post_command_result(const std::string& cmd_id,
                             const patask::core::CommandResult& res,
                             const std::string& bearer,
                             const std::string& base_url) {
        if (!is_safe_command_id(cmd_id) || !patask::core::detail::isSafeBearerToken(bearer)) return;
        std::ostringstream oss;
        oss << "{\"ok\":" << (res.ok ? "true" : "false")
            << ",\"result\":" << (res.resultJson.empty() ? "{}" : res.resultJson);
        if (!res.error.empty()) {
            oss << ",\"error\":\"" << patask::core::detail::jsonEscape(res.error) << "\"";
        } else {
            oss << ",\"error\":null";
        }
        oss << "}";
#ifdef _WIN32
        (void)patask::core::detail::defaultWinHttpPost(
            base_url + "/api/bridge/commands/" + cmd_id + "/result", oss.str(), bearer, 12000);
#else
        (void)base_url;
#endif
    }

    void process_poll_commands(const std::string& poll_body, const std::string& bearer, const std::string& base_url) {
        if (poll_body.empty()) return;
        rapidjson::Document doc;
        if (doc.Parse(poll_body.c_str()).HasParseError() || !doc.IsObject()) return;
        if (!doc.HasMember("commands") || !doc["commands"].IsArray()) return;

        for (const auto& cv : doc["commands"].GetArray()) {
            if (!cv.IsObject()) continue;
            if (!cv.HasMember("id") || !cv["id"].IsString() || !cv.HasMember("action") || !cv["action"].IsString()) continue;
            const std::string cmd_id = cv["id"].GetString();
            const std::string action = cv["action"].GetString();
            if (!is_safe_command_id(cmd_id) || action.empty()) continue;

            std::string params_json = "{}";
            if (cv.HasMember("params") && !cv["params"].IsNull()) {
                params_json = json_stringify(cv["params"]);
            }

            auto job = std::make_shared<IncomingCommand>();
            job->cmd_id = cmd_id;
            job->action = action;
            job->params_json = std::move(params_json);
            {
                std::lock_guard<std::mutex> clk(cmd_mtx);
                incoming_cmds.push_back(job);
            }

            // Wait up to 8 seconds for main UI thread to execute the command
            patask::core::CommandResult exec_res = patask::core::CommandResult::failure("UI thread timeout");
            {
                std::unique_lock<std::mutex> dl(*job->done_mtx);
                if (job->done_cv->wait_for(dl, std::chrono::seconds(8), [&]() { return job->completed; })) {
                    exec_res = job->result;
                }
            }
            post_command_result(cmd_id, exec_res, bearer, base_url);
        }
    }

    void worker_loop() {
        while (true) {
            bool do_stop = false;
            bool do_disc = false;
            bool do_pair = false;
            bool has_tok = false;
            PendingUpload upload_job;
            bool has_upload = false;
            std::string cur_base;

            {
                std::unique_lock<std::mutex> lock(state_mtx);
                do_stop = stopping;
                do_disc = disconnect_requested;
                do_pair = pairing_requested;
                has_tok = client && !client->getSessionToken().empty();
                cur_base = api_base_url;
                if (!pending_uploads.empty() && has_tok) {
                    upload_job = std::move(pending_uploads.front());
                    pending_uploads.pop_front();
                    has_upload = true;
                }
                if (do_stop) return;
                if (!do_disc && !do_pair && !has_tok && !has_upload) {
                    wake_cv.wait_for(lock, std::chrono::milliseconds(500));
                    continue;
                }
            }

            try {
                if (do_disc) {
                    if (client) client->disconnect();
                    std::lock_guard<std::mutex> lock(state_mtx);
                    disconnect_requested = false;
                    conn_state = PataskConnState::Disconnected;
                    status_text = "Desconectado";
                    save_persisted_config_locked();
                    continue;
                }

                if (has_upload && client) {
                    const auto up_res = client->uploadArtifactBytes(
                        upload_job.filename, upload_job.bytes, upload_job.kind, upload_job.content_type);
                    std::lock_guard<std::mutex> lock(state_mtx);
                    status_text = up_res.ok ? ("Subido: " + upload_job.filename) : ("Error subida: " + up_res.error);
                    continue;
                }

                if (do_pair && client) {
                    std::string dc;
                    std::int64_t exp_ms = 0;
                    {
                        std::lock_guard<std::mutex> lock(state_mtx);
                        dc = pending_device_code;
                        exp_ms = pairing_expires_ms;
                    }
                    if (dc.empty()) {
                        const auto init = client->initPairing();
                        if (!init.ok) {
                            std::lock_guard<std::mutex> lock(state_mtx);
                            pairing_requested = false;
                            conn_state = PataskConnState::Error;
                            status_text = "No se pudo conectar con PaTask";
                            continue;
                        }
                        {
                            std::lock_guard<std::mutex> lock(state_mtx);
                            pending_device_code = init.deviceCode;
                            pending_user_code = init.userCode;
                            pending_verify_url = init.verifyUrl;
                            pairing_expires_ms = patask::core::detail::nowMs() + 600000;
                            conn_state = PataskConnState::Pairing;
                            status_text = "Esperando: " + init.userCode;
                        }
                        if (!init.verifyUrl.empty()) {
                            open_url_in_browser(init.verifyUrl);
                        }
                        std::unique_lock<std::mutex> lock(state_mtx);
                        wake_cv.wait_for(lock, std::chrono::milliseconds(1500));
                        continue;
                    }

                    if (exp_ms > 0 && patask::core::detail::nowMs() > exp_ms) {
                        std::lock_guard<std::mutex> lock(state_mtx);
                        pairing_requested = false;
                        pending_device_code.clear();
                        pending_user_code.clear();
                        conn_state = PataskConnState::Error;
                        status_text = "Código expirado";
                        continue;
                    }

                    const std::string st = client->pollPairingOnce(dc);
                    if (st == "authorized") {
                        std::lock_guard<std::mutex> lock(state_mtx);
                        pairing_requested = false;
                        pending_device_code.clear();
                        pending_user_code.clear();
                        pending_verify_url.clear();
                        conn_state = PataskConnState::Connected;
                        status_text = "Conectado";
                        save_persisted_config_locked();
                        continue;
                    }
                    if (st == "expired" || st == "not_found" || st == "consumed") {
                        std::lock_guard<std::mutex> lock(state_mtx);
                        pairing_requested = false;
                        pending_device_code.clear();
                        pending_user_code.clear();
                        conn_state = PataskConnState::Disconnected;
                        status_text = "Emparejamiento " + st;
                        continue;
                    }

                    std::unique_lock<std::mutex> lock(state_mtx);
                    wake_cv.wait_for(lock, std::chrono::milliseconds(1500));
                    continue;
                }

                if (has_tok && client) {
                    last_poll_body.clear();
                    const bool ok = client->pollOnce(4.0);
                    const std::string tok_after = client->getSessionToken();
                    if (!ok) {
                        std::unique_lock<std::mutex> lock(state_mtx);
                        if (tok_after.empty()) {
                            conn_state = PataskConnState::Disconnected;
                            status_text = "Sesión revocada";
                            save_persisted_config_locked();
                        } else {
                            conn_state = PataskConnState::Error;
                            status_text = "Reconectando...";
                        }
                        wake_cv.wait_for(lock, std::chrono::milliseconds(2000));
                        continue;
                    }

                    {
                        std::lock_guard<std::mutex> lock(state_mtx);
                        conn_state = PataskConnState::Connected;
                        if (status_text == "Reconectando..." || status_text == "Desconectado") {
                            status_text = "Conectado";
                        }
                    }

                    if (!last_poll_body.empty()) {
                        process_poll_commands(last_poll_body, tok_after, cur_base);
                    }

                    std::unique_lock<std::mutex> lock(state_mtx);
                    wake_cv.wait_for(lock, std::chrono::milliseconds(150));
                }
            } catch (...) {
                std::unique_lock<std::mutex> lock(state_mtx);
                conn_state = PataskConnState::Error;
                status_text = "Error de red";
                wake_cv.wait_for(lock, std::chrono::milliseconds(2000));
            }
        }
    }
};

ObservePataskBridge::ObservePataskBridge() : impl_(std::make_unique<Impl>()) {}
ObservePataskBridge::~ObservePataskBridge() = default;

void ObservePataskBridge::start() { impl_->start(); }
void ObservePataskBridge::stop() { impl_->stop(); }

void ObservePataskBridge::start_pairing() {
    {
        std::lock_guard<std::mutex> lock(impl_->state_mtx);
        impl_->pending_device_code.clear();
        impl_->pending_user_code.clear();
        impl_->pending_verify_url.clear();
        impl_->pairing_expires_ms = 0;
        impl_->pairing_requested = true;
        impl_->conn_state = PataskConnState::Pairing;
        impl_->status_text = "Iniciando emparejamiento...";
    }
    impl_->start();
    impl_->wake_cv.notify_all();
}

void ObservePataskBridge::cancel_pairing() {
    {
        std::lock_guard<std::mutex> lock(impl_->state_mtx);
        impl_->pairing_requested = false;
        impl_->pending_device_code.clear();
        impl_->pending_user_code.clear();
        impl_->pending_verify_url.clear();
        if (!impl_->client || impl_->client->getSessionToken().empty()) {
            impl_->conn_state = PataskConnState::Disconnected;
            impl_->status_text = "Desconectado";
        }
    }
    impl_->wake_cv.notify_all();
}

void ObservePataskBridge::disconnect() {
    {
        std::lock_guard<std::mutex> lock(impl_->state_mtx);
        impl_->pairing_requested = false;
        impl_->pending_device_code.clear();
        impl_->pending_user_code.clear();
        impl_->disconnect_requested = true;
        impl_->conn_state = PataskConnState::Disconnected;
        impl_->status_text = "Desconectando...";
    }
    impl_->wake_cv.notify_all();
}

void ObservePataskBridge::set_api_base_url(const std::string& url) {
    if (!patask::core::detail::isSafeBridgeUrl(url, false)) return;
    const std::string norm = patask::core::detail::trimTrailingSlashes(url);
    {
        std::lock_guard<std::mutex> lock(impl_->state_mtx);
        if (norm == impl_->api_base_url) return;
        if (impl_->client && !impl_->client->getSessionToken().empty()) {
            impl_->client->setSessionToken({});
        }
        impl_->api_base_url = norm;
        impl_->pairing_requested = false;
        impl_->pending_device_code.clear();
        impl_->pending_user_code.clear();
        impl_->conn_state = PataskConnState::Disconnected;
        impl_->status_text = "Servidor actualizado";
        impl_->rebuild_client_locked();
        impl_->save_persisted_config_locked();
    }
    impl_->wake_cv.notify_all();
}

void ObservePataskBridge::set_control_mode(const std::string& mode) {
    if (mode != "suggest" && mode != "assisted" && mode != "autonomous") return;
    {
        std::lock_guard<std::mutex> lock(impl_->state_mtx);
        impl_->control_mode = mode;
        if (impl_->client) impl_->client->setControlMode(mode);
        impl_->save_persisted_config_locked();
    }
    impl_->wake_cv.notify_all();
}

void ObservePataskBridge::update_scene_telemetry(const observe::core::Project& project,
                                                 std::size_t active_group_idx,
                                                 double blur_threshold) {
    if (!impl_->client) return;

    std::size_t blurry = 0, excluded = 0, priors = 0, registered = 0, guides = 0;
    std::size_t dense_pts = 0, mesh_tris = 0, islands = 0;
    for (const auto& ph : project.photos) {
        if (ph.sharpness_score >= 0.0 && ph.sharpness_score < blur_threshold) ++blurry;
        if (ph.excluded_blurry) ++excluded;
        if (ph.prior_pose.has_value()) ++priors;
        if (ph.computed_pose.has_value()) ++registered;
    }
    std::string group_name = "-";
    if (!project.groups.empty()) {
        const auto& g = project.groups[active_group_idx % project.groups.size()];
        group_name = g.name;
        guides = g.environment.guide_objects.size();
        dense_pts = g.environment.points.size();
        islands = g.environment.islands.size();
        for (const auto& m : g.models) mesh_tris += m.preview.indices.size() / 3;
    }

    impl_->client->setContext({
        {"project", project.name},
        {"active_group", group_name},
        {"default_class", std::string(to_string(project.default_unassigned_class))}
    });
    impl_->client->setMetric("observe:photos_total", static_cast<double>(project.photos.size()), "photos");
    impl_->client->setMetric("observe:photos_registered", static_cast<double>(registered), "photos");
    impl_->client->setMetric("observe:photos_blurry", static_cast<double>(blurry), "photos");
    impl_->client->setMetric("observe:photos_excluded", static_cast<double>(excluded), "photos");
    impl_->client->setMetric("observe:photos_with_prior", static_cast<double>(priors), "photos");
    impl_->client->setMetric("observe:guides_3d", static_cast<double>(guides), "guides");
    impl_->client->setMetric("observe:islands", static_cast<double>(islands), "islands");
    impl_->client->setMetric("observe:points_3d", static_cast<double>(dense_pts), "points");
    impl_->client->setMetric("observe:mesh_triangles", static_cast<double>(mesh_tris), "tris");
}

void ObservePataskBridge::set_sfm_trigger_callback(std::function<bool(bool additive)> cb) {
    impl_->sfm_trigger_cb = std::move(cb);
}

void ObservePataskBridge::set_action_callbacks(ActionCallbacks cbs) {
    impl_->sfm_trigger_cb = cbs.run_sfm;
    impl_->action_cbs = std::move(cbs);
}

void ObservePataskBridge::pump_main_thread_commands(observe::core::Project& project,
                                                    std::size_t active_group_idx,
                                                    double blur_threshold,
                                                    const std::function<void(const std::string&)>& log_fn,
                                                    bool& out_scene_mutated) {
    std::deque<std::shared_ptr<Impl::IncomingCommand>> batch;
    {
        std::lock_guard<std::mutex> clk(impl_->cmd_mtx);
        if (impl_->incoming_cmds.empty()) return;
        batch.swap(impl_->incoming_cmds);
    }

    impl_->active_project = &project;
    impl_->active_group_idx = active_group_idx;
    impl_->active_blur_threshold = blur_threshold;
    impl_->active_log_fn = &log_fn;
    impl_->active_mutated_flag = &out_scene_mutated;

    for (auto& job : batch) {
        patask::core::CommandResult res = impl_->client
            ? impl_->client->dispatchLocal(job->action, job->params_json, false)
            : patask::core::CommandResult::failure("Bridge not ready");
        {
            std::lock_guard<std::mutex> dl(*job->done_mtx);
            job->result = std::move(res);
            job->completed = true;
        }
        job->done_cv->notify_all();
    }

    impl_->active_project = nullptr;
    impl_->active_log_fn = nullptr;
    impl_->active_mutated_flag = nullptr;
}

int ObservePataskBridge::apply_pending_suggestions(observe::core::Project& project,
                                                   std::size_t active_group_idx,
                                                   double blur_threshold,
                                                   const std::function<void(const std::string&)>& log_fn,
                                                   bool& out_scene_mutated) {
    if (!impl_->client) return 0;
    impl_->active_project = &project;
    impl_->active_group_idx = active_group_idx;
    impl_->active_blur_threshold = blur_threshold;
    impl_->active_log_fn = &log_fn;
    impl_->active_mutated_flag = &out_scene_mutated;
    const int n = impl_->client->applyPendingSuggestions();
    impl_->active_project = nullptr;
    impl_->active_log_fn = nullptr;
    impl_->active_mutated_flag = nullptr;
    return n;
}

void ObservePataskBridge::dismiss_pending_suggestions() {
    // Rebuild client staged queue cleanly without disconnecting
    std::lock_guard<std::mutex> lock(impl_->state_mtx);
    impl_->rebuild_client_locked();
}

bool ObservePataskBridge::upload_project_snapshot_async(const observe::core::Project& project) {
    std::lock_guard<std::mutex> lock(impl_->state_mtx);
    if (!impl_->client || impl_->client->getSessionToken().empty()) return false;
    const std::string json = serialize_project_to_json(project);
    if (json.empty() || json.size() > 14U * 1024U * 1024U) return false;
    impl_->pending_uploads.push_back({
        (project.id.empty() ? "observe_project" : project.id) + ".observe.json",
        json,
        "observe_project_json",
        "application/json"
    });
    impl_->status_text = "Subiendo snapshot...";
    impl_->wake_cv.notify_all();
    return true;
}

PataskBridgeSnapshot ObservePataskBridge::snapshot() const {
    PataskBridgeSnapshot out;
    out.sdk_enabled = true;
    std::lock_guard<std::mutex> lock(impl_->state_mtx);
    out.state = impl_->conn_state;
    out.status_text = impl_->status_text;
    out.user_code = impl_->pending_user_code;
    out.verify_url = impl_->pending_verify_url;
    out.api_base_url = impl_->api_base_url;
    out.control_mode = impl_->control_mode;
    if (impl_->client) {
        out.frontend_url = impl_->client->getFrontendUrl();
        out.pending_suggestions = impl_->client->pendingSuggestionCount();
        for (const auto& a : impl_->client->getRecentActivity()) {
            out.recent_activity.push_back({a.timestampMs, a.action, a.ok, a.summary});
        }
    }
    return out;
}

#else

struct ObservePataskBridge::Impl {};
ObservePataskBridge::ObservePataskBridge() : impl_(std::make_unique<Impl>()) {}
ObservePataskBridge::~ObservePataskBridge() = default;
void ObservePataskBridge::start() {}
void ObservePataskBridge::stop() {}
void ObservePataskBridge::start_pairing() {}
void ObservePataskBridge::cancel_pairing() {}
void ObservePataskBridge::disconnect() {}
void ObservePataskBridge::set_api_base_url(const std::string&) {}
void ObservePataskBridge::set_control_mode(const std::string&) {}
void ObservePataskBridge::update_scene_telemetry(const observe::core::Project&, std::size_t, double) {}
void ObservePataskBridge::set_sfm_trigger_callback(std::function<bool(bool)>) {}
void ObservePataskBridge::set_action_callbacks(ActionCallbacks) {}
void ObservePataskBridge::pump_main_thread_commands(observe::core::Project&, std::size_t, double,
                                                    const std::function<void(const std::string&)>&, bool&) {}
int ObservePataskBridge::apply_pending_suggestions(observe::core::Project&, std::size_t, double,
                                                   const std::function<void(const std::string&)>&, bool&) { return 0; }
void ObservePataskBridge::dismiss_pending_suggestions() {}
bool ObservePataskBridge::upload_project_snapshot_async(const observe::core::Project&) { return false; }
PataskBridgeSnapshot ObservePataskBridge::snapshot() const { return {}; }

#endif

} // namespace observe::app

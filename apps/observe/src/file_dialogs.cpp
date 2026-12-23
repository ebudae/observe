#include "file_dialogs.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <commdlg.h>
#include <shobjidl.h>
#endif

namespace observe::app {

namespace {

#ifdef _WIN32
std::wstring utf8_to_wide(const std::string& s) {
    if (s.empty()) return {};
    const int len = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    if (len <= 0) return {};
    std::wstring out(static_cast<std::size_t>(len - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, out.data(), len);
    return out;
}
#endif

} // namespace

std::optional<std::filesystem::path> open_project_dialog() {
#ifdef _WIN32
    wchar_t file_buf[4096] = {};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"Proyecto Observe (*.observe.json;*.json)\0*.observe.json;*.json\0Todos los archivos (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.lpstrTitle = L"Abrir proyecto Observe";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) {
        return std::filesystem::path(file_buf);
    }
#endif
    return std::nullopt;
}

std::optional<std::filesystem::path> save_project_dialog(const std::string& default_filename) {
#ifdef _WIN32
    wchar_t file_buf[4096] = {};
    const std::wstring def_w = utf8_to_wide(default_filename);
    if (!def_w.empty() && def_w.size() < std::size(file_buf)) {
        wcsncpy_s(file_buf, def_w.c_str(), _TRUNCATE);
    }

    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"Proyecto Observe (*.observe.json)\0*.observe.json\0JSON (*.json)\0*.json\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.lpstrDefExt = L"observe.json";
    ofn.lpstrTitle = L"Guardar proyecto Observe";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetSaveFileNameW(&ofn)) {
        return std::filesystem::path(file_buf);
    }
#endif
    return std::nullopt;
}

std::vector<std::filesystem::path> open_photos_dialog() {
    std::vector<std::filesystem::path> results;
#ifdef _WIN32
    std::vector<wchar_t> file_buf(65536, L'\0');
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"Imagenes (*.jpg;*.jpeg;*.png;*.bmp;*.tga)\0*.jpg;*.jpeg;*.png;*.bmp;*.tga\0Todos (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf.data();
    ofn.nMaxFile = static_cast<DWORD>(file_buf.size());
    ofn.lpstrTitle = L"Seleccionar fotos para anadir al grupo";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_ALLOWMULTISELECT | OFN_EXPLORER | OFN_NOCHANGEDIR;

    if (GetOpenFileNameW(&ofn)) {
        const wchar_t* p = file_buf.data();
        const std::filesystem::path first(p);
        p += wcslen(p) + 1;
        if (*p == L'\0') {
            results.push_back(first);
        } else {
            while (*p != L'\0') {
                results.push_back(first / std::filesystem::path(p));
                p += wcslen(p) + 1;
            }
        }
    }
#endif
    return results;
}

std::optional<std::filesystem::path> open_video_file_dialog() {
#ifdef _WIN32
    wchar_t file_buf[4096] = {};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter =
        L"Videos (*.mp4;*.mov;*.avi;*.wmv;*.mkv;*.m4v)\0*.mp4;*.mov;*.avi;*.wmv;*.mkv;*.m4v\0"
        L"Todos los archivos (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.lpstrTitle = L"Seleccionar video para extraer fotogramas nitidos";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) {
        return std::filesystem::path(file_buf);
    }
#endif
    return std::nullopt;
}

std::optional<std::filesystem::path> open_folder_dialog() {
#ifdef _WIN32
    std::optional<std::filesystem::path> result;
    const HRESULT hr_init = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    const bool did_init = SUCCEEDED(hr_init);

    IFileOpenDialog* dialog = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL,
                                   IID_IFileOpenDialog, reinterpret_cast<void**>(&dialog)))) {
        DWORD opts = 0;
        if (SUCCEEDED(dialog->GetOptions(&opts))) {
            dialog->SetOptions(opts | FOS_PICKFOLDERS | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM);
        }
        dialog->SetTitle(L"Seleccionar carpeta con fotos");
        if (SUCCEEDED(dialog->Show(nullptr))) {
            IShellItem* item = nullptr;
            if (SUCCEEDED(dialog->GetResult(&item)) && item) {
                PWSTR path_w = nullptr;
                if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path_w)) && path_w) {
                    result = std::filesystem::path(path_w);
                    CoTaskMemFree(path_w);
                }
                item->Release();
            }
        }
        dialog->Release();
    }

    if (did_init) {
        CoUninitialize();
    }
    return result;
#else
    return std::nullopt;
#endif
}

std::optional<std::filesystem::path> open_model_dialog() {
#ifdef _WIN32
    wchar_t file_buf[4096] = {};
    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter =
        L"Modelos 3D (*.obj;*.ply;*.gltf;*.glb;*.fbx;*.stl;*.dae)\0*.obj;*.ply;*.gltf;*.glb;*.fbx;*.stl;*.dae\0"
        L"Todos los archivos (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.lpstrTitle = L"Importar modelo 3D o nube de puntos al grupo";
    ofn.Flags = OFN_PATHMUSTEXIST | OFN_FILEMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetOpenFileNameW(&ofn)) {
        return std::filesystem::path(file_buf);
    }
#endif
    return std::nullopt;
}

std::optional<std::filesystem::path> save_point_cloud_ply_dialog(const std::string& default_filename) {
#ifdef _WIN32
    wchar_t file_buf[4096] = {};
    const std::wstring def_w = utf8_to_wide(default_filename);
    if (!def_w.empty() && def_w.size() < std::size(file_buf)) {
        wcsncpy_s(file_buf, def_w.c_str(), _TRUNCATE);
    }

    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter = L"Nube de puntos PLY (*.ply)\0*.ply\0Todos los archivos (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.lpstrDefExt = L"ply";
    ofn.lpstrTitle = L"Exportar nube de puntos (.ply)";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetSaveFileNameW(&ofn)) {
        return std::filesystem::path(file_buf);
    }
#endif
    return std::nullopt;
}

std::optional<std::filesystem::path> save_mesh_dialog(const std::string& default_filename) {
#ifdef _WIN32
    wchar_t file_buf[4096] = {};
    const std::wstring def_w = utf8_to_wide(default_filename);
    if (!def_w.empty() && def_w.size() < std::size(file_buf)) {
        wcsncpy_s(file_buf, def_w.c_str(), _TRUNCATE);
    }

    OPENFILENAMEW ofn{};
    ofn.lStructSize = sizeof(ofn);
    ofn.lpstrFilter =
        L"Malla 3D glTF Binario con textura (*.glb)\0*.glb\0"
        L"Malla 3D Wavefront OBJ + MTL + PNG (*.obj)\0*.obj\0"
        L"Malla 3D con color PLY (*.ply)\0*.ply\0"
        L"Todos los archivos (*.*)\0*.*\0";
    ofn.lpstrFile = file_buf;
    ofn.nMaxFile = static_cast<DWORD>(std::size(file_buf));
    ofn.lpstrDefExt = L"glb";
    ofn.lpstrTitle = L"Exportar malla 3D (.glb / .obj / .ply)";
    ofn.Flags = OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (GetSaveFileNameW(&ofn)) {
        std::filesystem::path p(file_buf);
        if (p.extension().empty()) {
            if (ofn.nFilterIndex == 1) p.replace_extension(".glb");
            else if (ofn.nFilterIndex == 2) p.replace_extension(".obj");
            else if (ofn.nFilterIndex == 3) p.replace_extension(".ply");
        }
        return p;
    }
#endif
    return std::nullopt;
}

} // namespace observe::app

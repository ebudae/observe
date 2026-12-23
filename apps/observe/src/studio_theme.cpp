#include "studio_theme.hpp"

#include <rapidjson/document.h>
#include <rapidjson/prettywriter.h>
#include <rapidjson/stringbuffer.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace observe::app {

namespace {

ImVec4 rgba_hex(std::uint32_t hex, float a = 1.0f) noexcept {
    const float r = static_cast<float>((hex >> 16) & 0xFFu) / 255.0f;
    const float g = static_cast<float>((hex >> 8) & 0xFFu) / 255.0f;
    const float b = static_cast<float>(hex & 0xFFu) / 255.0f;
    return ImVec4(r, g, b, a);
}

ImVec4 with_alpha(const ImVec4& c, float a) noexcept {
    return ImVec4(c.x, c.y, c.z, std::clamp(a, 0.0f, 1.0f));
}

std::filesystem::path get_ui_prefs_path() {
#ifdef _WIN32
    wchar_t appdata[MAX_PATH]{};
    const DWORD n = GetEnvironmentVariableW(L"APPDATA", appdata, MAX_PATH);
    if (n > 0 && n < MAX_PATH) {
        return std::filesystem::path(appdata) / L"Observe" / L"ui_prefs.json";
    }
#endif
    std::error_code ec;
    return std::filesystem::temp_directory_path(ec) / "Observe" / "ui_prefs.json";
}

StudioThemeColors build_preset_colors(StudioThemePreset preset) noexcept {
    StudioThemeColors t;
    t.preset = preset;

    switch (preset) {
        case StudioThemePreset::StudioLight:
            // Crisp porcelain white / Dieter Rams ivory hardware
            t.is_light         = true;
            t.is_glossy        = false;
            t.bg_deep          = rgba_hex(0xECEEF1);
            t.bg_header        = rgba_hex(0xF7F8FA);
            t.bg_panel         = rgba_hex(0xFAFBFC);
            t.bg_card          = rgba_hex(0xEAEDF2);
            t.bg_inset         = rgba_hex(0xE3E7EE);
            t.border_subtle    = rgba_hex(0xCFD4DC);
            t.accent           = rgba_hex(0xD96518);
            t.accent_secondary = rgba_hex(0x9E6C14);
            t.success          = rgba_hex(0x1E8744);
            t.warning          = rgba_hex(0xC26D10);
            t.danger_bg        = rgba_hex(0xFCE8E8);
            t.danger_fg        = rgba_hex(0xB82A2A);
            t.text_primary     = rgba_hex(0x191C22);
            t.text_muted       = rgba_hex(0x5C6470);
            t.viewport_bg      = {0.13f, 0.145f, 0.175f, 1.0f};
            t.grid_color       = {0.25f, 0.27f, 0.32f};
            break;

        case StudioThemePreset::SilverViolet:
            // Brushed machined silver panels + dark OLED 3D well + royal violet accents
            t.is_light         = true;
            t.is_glossy        = false;
            t.bg_deep          = rgba_hex(0xCFD5DE);
            t.bg_header        = rgba_hex(0xDDE2EA);
            t.bg_panel         = rgba_hex(0xC6CDD7);
            t.bg_card          = rgba_hex(0xB9C1CD);
            t.bg_inset         = rgba_hex(0xAFB8C5);
            t.border_subtle    = rgba_hex(0x949EAD);
            t.accent           = rgba_hex(0x7C3AED);
            t.accent_secondary = rgba_hex(0x5B21B6);
            t.success          = rgba_hex(0x16794B);
            t.warning          = rgba_hex(0xB45309);
            t.danger_bg        = rgba_hex(0xE8CFD4);
            t.danger_fg        = rgba_hex(0x9F1D2C);
            t.text_primary     = rgba_hex(0x161420);
            t.text_muted       = rgba_hex(0x464457);
            t.viewport_bg      = {0.065f, 0.060f, 0.095f, 1.0f};
            t.grid_color       = {0.20f, 0.19f, 0.28f};
            break;

        case StudioThemePreset::FrutigerAero:
            // Luminous aqua sky glass + cyan & emerald highlights
            t.is_light         = true;
            t.is_glossy        = true;
            t.bg_deep          = rgba_hex(0xC8ECFC);
            t.bg_header        = rgba_hex(0xE8F8FF);
            t.bg_panel         = rgba_hex(0xEEF9FF);
            t.bg_card          = rgba_hex(0xD9F2FF);
            t.bg_inset         = rgba_hex(0xC6E9FB);
            t.border_subtle    = rgba_hex(0x78C0E0);
            t.accent           = rgba_hex(0x009CE6);
            t.accent_secondary = rgba_hex(0x0076B8);
            t.success          = rgba_hex(0x199E46);
            t.warning          = rgba_hex(0xC07608);
            t.danger_bg        = rgba_hex(0xFBE1E5);
            t.danger_fg        = rgba_hex(0xB42336);
            t.text_primary     = rgba_hex(0x093148);
            t.text_muted       = rgba_hex(0x2C5D78);
            t.viewport_bg      = {0.055f, 0.125f, 0.185f, 1.0f};
            t.grid_color       = {0.16f, 0.30f, 0.40f};
            break;

        case StudioThemePreset::ObsidianStudio:
        default:
            // Deep velvet obsidian + warm hairline borders + amber & subtle gold craft
            t.is_light         = false;
            t.is_glossy        = false;
            t.bg_deep          = rgba_hex(0x0B0B0F);
            t.bg_header        = rgba_hex(0x111116);
            t.bg_panel         = rgba_hex(0x131319);
            t.bg_card          = rgba_hex(0x1A1A22);
            t.bg_inset         = rgba_hex(0x0E0E14);
            t.border_subtle    = rgba_hex(0x2A2826);
            t.accent           = rgba_hex(0xFF8A2B);
            t.accent_secondary = rgba_hex(0xD8AA4D);
            t.success          = rgba_hex(0xA7E848);
            t.warning          = rgba_hex(0xF0C86E);
            t.danger_bg        = rgba_hex(0x2B1718);
            t.danger_fg        = rgba_hex(0xFF9A9A);
            t.text_primary     = rgba_hex(0xF4F1E8);
            t.text_muted       = rgba_hex(0x9B9890);
            t.viewport_bg      = {0.045f, 0.048f, 0.062f, 1.0f};
            t.grid_color       = {0.16f, 0.17f, 0.21f};
            break;
    }

    t.accent_hover   = lift_color(t.accent, t.is_light ? -0.06f : 0.08f);
    t.accent_active  = lift_color(t.accent, t.is_light ? -0.13f : -0.08f);
    t.text_on_accent = contrasting_text_for(t.accent);
    return t;
}

} // namespace

const char* studio_theme_name(StudioThemePreset preset) noexcept {
    switch (preset) {
        case StudioThemePreset::ObsidianStudio: return "Obsidian Studio";
        case StudioThemePreset::StudioLight:    return "Studio Light";
        case StudioThemePreset::SilverViolet:   return "Silver Violet";
        case StudioThemePreset::FrutigerAero:   return "Frutiger Aero";
    }
    return "Obsidian Studio";
}

ImVec4 contrasting_text_for(const ImVec4& bg) noexcept {
    const float lum = 0.299f * bg.x + 0.587f * bg.y + 0.114f * bg.z;
    return (lum > 0.54f) ? rgba_hex(0x12110E) : rgba_hex(0xFAF8F3);
}

ImVec4 lift_color(const ImVec4& c, float delta) noexcept {
    return ImVec4(
        std::clamp(c.x + delta, 0.0f, 1.0f),
        std::clamp(c.y + delta, 0.0f, 1.0f),
        std::clamp(c.z + delta, 0.0f, 1.0f),
        c.w);
}

ImVec4 blend_color(const ImVec4& a, const ImVec4& b, float t) noexcept {
    const float k = std::clamp(t, 0.0f, 1.0f);
    return ImVec4(
        a.x + (b.x - a.x) * k,
        a.y + (b.y - a.y) * k,
        a.z + (b.z - a.z) * k,
        a.w + (b.w - a.w) * k);
}

void load_studio_fonts(StudioUiFonts& fonts) {
    ImGuiIO& io = ImGui::GetIO();
    const char* segoe_reg = "C:\\Windows\\Fonts\\segoeui.ttf";
    const char* segoe_sb  = "C:\\Windows\\Fonts\\seguisb.ttf";
    std::error_code ec;

    if (std::filesystem::exists(segoe_reg, ec) && !ec) {
        ImFontConfig cfg;
        cfg.OversampleH = 3;
        cfg.OversampleV = 2;
        cfg.PixelSnapH = true;
        fonts.regular = io.Fonts->AddFontFromFileTTF(segoe_reg, 16.0f, &cfg, io.Fonts->GetGlyphRangesDefault());

        if (std::filesystem::exists(segoe_sb, ec) && !ec) {
            fonts.semibold = io.Fonts->AddFontFromFileTTF(segoe_sb, 15.2f, &cfg, io.Fonts->GetGlyphRangesDefault());
        } else {
            fonts.semibold = fonts.regular;
        }
        fonts.small_font = io.Fonts->AddFontFromFileTTF(segoe_reg, 13.8f, &cfg, io.Fonts->GetGlyphRangesDefault());
    } else {
        fonts.regular = io.Fonts->AddFontDefault();
        fonts.semibold = fonts.regular;
        fonts.small_font = fonts.regular;
    }
}

void apply_studio_theme(StudioThemeState& theme) {
    StudioThemeColors t = build_preset_colors(theme.preset);
    if (theme.has_custom_accent) {
        t.accent = ImVec4(theme.custom_accent.x, theme.custom_accent.y, theme.custom_accent.z, 1.0f);
        t.accent_hover = lift_color(t.accent, t.is_light ? -0.06f : 0.08f);
        t.accent_active = lift_color(t.accent, t.is_light ? -0.13f : -0.08f);
        t.accent_secondary = t.is_light ? lift_color(t.accent, -0.14f) : blend_color(t.accent, rgba_hex(0xF4F1E8), 0.25f);
        t.text_on_accent = contrasting_text_for(t.accent);
    }
    theme.colors = t;

    ImGuiStyle& s = ImGui::GetStyle();
    s.WindowPadding      = ImVec2(10.0f, 9.0f);
    s.FramePadding       = ImVec2(8.0f, 4.5f);
    s.CellPadding        = ImVec2(6.0f, 4.0f);
    s.ItemSpacing        = ImVec2(7.0f, 5.5f);
    s.ItemInnerSpacing   = ImVec2(5.0f, 4.0f);
    s.IndentSpacing      = 16.0f;
    s.WindowRounding     = 0.0f; // Crisp tiled desktop panes
    s.ChildRounding      = 7.0f;
    s.FrameRounding      = 5.5f;
    s.PopupRounding      = 8.0f;
    s.TabRounding        = 5.5f;
    s.ScrollbarRounding  = 6.0f;
    s.GrabRounding       = 4.5f;
    s.WindowBorderSize   = 1.0f;
    s.ChildBorderSize    = 1.0f;
    s.PopupBorderSize    = 1.0f;
    s.FrameBorderSize    = 1.0f;
    s.TabBorderSize      = 0.0f;
    s.ScrollbarSize      = 10.0f;
    s.GrabMinSize        = 10.0f;
    s.WindowMinSize      = ImVec2(4.0f, 4.0f);

    const float hover_delta  = t.is_light ? -0.045f : 0.055f;
    const float active_delta = t.is_light ? -0.09f  : 0.10f;

    ImVec4* c = s.Colors;
    c[ImGuiCol_Text]                   = t.text_primary;
    c[ImGuiCol_TextDisabled]           = t.text_muted;
    c[ImGuiCol_WindowBg]               = t.bg_panel;
    c[ImGuiCol_ChildBg]                = t.bg_inset;
    c[ImGuiCol_PopupBg]                = with_alpha(t.bg_panel, 0.98f);
    c[ImGuiCol_Border]                 = t.border_subtle;
    c[ImGuiCol_BorderShadow]           = ImVec4(0, 0, 0, 0);

    c[ImGuiCol_FrameBg]                = t.bg_card;
    c[ImGuiCol_FrameBgHovered]         = lift_color(t.bg_card, hover_delta);
    c[ImGuiCol_FrameBgActive]          = lift_color(t.bg_card, active_delta);

    c[ImGuiCol_TitleBg]                = t.bg_header;
    c[ImGuiCol_TitleBgActive]          = t.bg_header;
    c[ImGuiCol_TitleBgCollapsed]       = t.bg_header;
    c[ImGuiCol_MenuBarBg]              = t.bg_header;

    c[ImGuiCol_ScrollbarBg]            = t.bg_deep;
    c[ImGuiCol_ScrollbarGrab]          = blend_color(t.bg_card, t.text_muted, 0.35f);
    c[ImGuiCol_ScrollbarGrabHovered]   = blend_color(t.bg_card, t.text_muted, 0.55f);
    c[ImGuiCol_ScrollbarGrabActive]    = t.accent;

    c[ImGuiCol_CheckMark]              = t.accent;
    c[ImGuiCol_SliderGrab]             = t.accent;
    c[ImGuiCol_SliderGrabActive]       = t.accent_hover;

    c[ImGuiCol_Button]                 = t.bg_card;
    c[ImGuiCol_ButtonHovered]          = lift_color(t.bg_card, hover_delta);
    c[ImGuiCol_ButtonActive]           = blend_color(t.bg_card, t.accent, 0.25f);

    c[ImGuiCol_Header]                 = with_alpha(t.accent, t.is_light ? 0.16f : 0.20f);
    c[ImGuiCol_HeaderHovered]          = with_alpha(t.accent, t.is_light ? 0.24f : 0.30f);
    c[ImGuiCol_HeaderActive]           = with_alpha(t.accent, t.is_light ? 0.34f : 0.42f);

    c[ImGuiCol_Separator]              = with_alpha(t.border_subtle, 0.85f);
    c[ImGuiCol_SeparatorHovered]       = t.accent;
    c[ImGuiCol_SeparatorActive]        = t.accent_active;

    c[ImGuiCol_ResizeGrip]             = with_alpha(t.border_subtle, 0.65f);
    c[ImGuiCol_ResizeGripHovered]      = t.accent;
    c[ImGuiCol_ResizeGripActive]       = t.accent_active;

    c[ImGuiCol_Tab]                    = t.bg_inset;
    c[ImGuiCol_TabHovered]             = lift_color(t.bg_card, hover_delta);
    c[ImGuiCol_TabSelected]            = t.bg_card;
    c[ImGuiCol_TabSelectedOverline]    = t.accent;
    c[ImGuiCol_TabDimmed]              = t.bg_inset;
    c[ImGuiCol_TabDimmedSelected]      = t.bg_card;

    c[ImGuiCol_PlotHistogram]          = t.accent;
    c[ImGuiCol_PlotHistogramHovered]   = t.accent_hover;
    c[ImGuiCol_TextSelectedBg]         = with_alpha(t.accent, 0.30f);
    c[ImGuiCol_NavHighlight]           = t.accent;
    c[ImGuiCol_ModalWindowDimBg]       = t.is_light ? ImVec4(0.08f, 0.10f, 0.14f, 0.42f) : ImVec4(0.02f, 0.02f, 0.04f, 0.62f);
}

void load_studio_theme_prefs(StudioThemeState& theme) {
    const auto path = get_ui_prefs_path();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        apply_studio_theme(theme);
        return;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    rapidjson::Document doc;
    if (!doc.Parse(oss.str().c_str()).HasParseError() && doc.IsObject()) {
        if (doc.HasMember("theme") && doc["theme"].IsInt()) {
            const int v = std::clamp(doc["theme"].GetInt(), 0, 3);
            theme.preset = static_cast<StudioThemePreset>(v);
        }
        if (doc.HasMember("custom_accent") && doc["custom_accent"].IsArray() && doc["custom_accent"].Size() == 3 &&
            doc["custom_accent"][0].IsNumber() && doc["custom_accent"][1].IsNumber() && doc["custom_accent"][2].IsNumber()) {
            theme.has_custom_accent = true;
            theme.custom_accent = ImVec4(
                std::clamp(static_cast<float>(doc["custom_accent"][0].GetDouble()), 0.0f, 1.0f),
                std::clamp(static_cast<float>(doc["custom_accent"][1].GetDouble()), 0.0f, 1.0f),
                std::clamp(static_cast<float>(doc["custom_accent"][2].GetDouble()), 0.0f, 1.0f),
                1.0f);
        } else {
            theme.has_custom_accent = false;
        }
    }
    apply_studio_theme(theme);
}

void save_studio_theme_prefs(const StudioThemeState& theme) {
    const auto path = get_ui_prefs_path();
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);

    rapidjson::Document doc(rapidjson::kObjectType);
    auto& a = doc.GetAllocator();
    doc.AddMember("theme", static_cast<int>(theme.preset), a);
    if (theme.has_custom_accent) {
        rapidjson::Value arr(rapidjson::kArrayType);
        arr.PushBack(theme.custom_accent.x, a)
           .PushBack(theme.custom_accent.y, a)
           .PushBack(theme.custom_accent.z, a);
        doc.AddMember("custom_accent", arr, a);
    }

    rapidjson::StringBuffer sb;
    rapidjson::PrettyWriter<rapidjson::StringBuffer> w(sb);
    doc.Accept(w);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (ofs.is_open()) {
        ofs.write(sb.GetString(), static_cast<std::streamsize>(sb.GetSize()));
    }
}

bool studio_accent_button(const StudioThemeColors& c, const char* label, const ImVec2& size) {
    ImGui::PushStyleColor(ImGuiCol_Button, c.accent);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, c.accent_hover);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, c.accent_active);
    ImGui::PushStyleColor(ImGuiCol_Text, c.text_on_accent);
    ImGui::PushStyleColor(ImGuiCol_Border, lift_color(c.accent, c.is_light ? -0.14f : 0.14f));
    const bool clicked = ImGui::Button(label, size);
    ImGui::PopStyleColor(5);
    return clicked;
}

bool studio_pill_button(const StudioThemeColors& c, const char* label, bool active, bool compact) {
    if (active) {
        ImGui::PushStyleColor(ImGuiCol_Button, c.accent);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, c.accent_hover);
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, c.accent_active);
        ImGui::PushStyleColor(ImGuiCol_Text, c.text_on_accent);
        ImGui::PushStyleColor(ImGuiCol_Border, lift_color(c.accent, c.is_light ? -0.12f : 0.12f));
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, c.bg_card);
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, lift_color(c.bg_card, c.is_light ? -0.05f : 0.06f));
        ImGui::PushStyleColor(ImGuiCol_ButtonActive, blend_color(c.bg_card, c.accent, 0.25f));
        ImGui::PushStyleColor(ImGuiCol_Text, c.text_primary);
        ImGui::PushStyleColor(ImGuiCol_Border, c.border_subtle);
    }
    const bool clicked = compact ? ImGui::SmallButton(label) : ImGui::Button(label);
    ImGui::PopStyleColor(5);
    return clicked;
}

bool studio_step_button(const StudioThemeColors& c,
                        const char* label,
                        const ImVec4& indicator_col,
                        bool active,
                        const ImVec2& size) {
    const ImVec4 fill = active
        ? blend_color(c.bg_card, indicator_col, c.is_light ? 0.22f : 0.30f)
        : blend_color(c.bg_card, indicator_col, c.is_light ? 0.08f : 0.11f);
    const ImVec4 hov = blend_color(c.bg_card, indicator_col, c.is_light ? 0.26f : 0.34f);
    const ImVec4 act = blend_color(c.bg_card, indicator_col, c.is_light ? 0.34f : 0.44f);
    const ImVec4 bdr = with_alpha(indicator_col, active ? 0.85f : 0.52f);

    ImGui::PushStyleColor(ImGuiCol_Button, fill);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hov);
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, act);
    ImGui::PushStyleColor(ImGuiCol_Border, bdr);
    ImGui::PushStyleColor(ImGuiCol_Text, c.text_primary);
    const bool clicked = ImGui::Button(label, size);
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();
    // Subtle crisp colored accent strip on left edge (clean studio hierarchy, never neon glare)
    ImGui::GetWindowDrawList()->AddRectFilled(
        ImVec2(rmin.x + 1.0f, rmin.y + 4.0f),
        ImVec2(rmin.x + 4.0f, rmax.y - 4.0f),
        ImGui::ColorConvertFloat4ToU32(indicator_col),
        2.0f);
    ImGui::PopStyleColor(5);
    return clicked;
}

bool studio_danger_button(const StudioThemeColors& c, const char* label, const ImVec2& size, bool compact) {
    ImGui::PushStyleColor(ImGuiCol_Button, c.danger_bg);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, lift_color(c.danger_bg, c.is_light ? -0.05f : 0.08f));
    ImGui::PushStyleColor(ImGuiCol_ButtonActive, lift_color(c.danger_bg, c.is_light ? -0.10f : 0.14f));
    ImGui::PushStyleColor(ImGuiCol_Text, c.danger_fg);
    ImGui::PushStyleColor(ImGuiCol_Border, with_alpha(c.danger_fg, 0.45f));
    const bool clicked = compact ? ImGui::SmallButton(label) : ImGui::Button(label, size);
    ImGui::PopStyleColor(5);
    return clicked;
}

bool studio_undo_redo_button(const StudioThemeColors& c,
                             const char* id,
                             bool is_redo,
                             bool enabled,
                             const char* tooltip) {
    ImGui::BeginDisabled(!enabled);
    const ImVec2 sz(26.0f, 20.0f);
    const bool clicked = ImGui::InvisibleButton(id, sz);
    const bool hovered = enabled && ImGui::IsItemHovered();
    const bool active  = enabled && ImGui::IsItemActive();

    const ImVec2 p0 = ImGui::GetItemRectMin();
    const ImVec2 p1 = ImGui::GetItemRectMax();
    ImDrawList* dl = ImGui::GetWindowDrawList();

    const float alpha = enabled ? 1.0f : 0.36f;
    ImVec4 bg = c.bg_card;
    if (active) bg = lift_color(bg, c.is_light ? -0.09f : 0.10f);
    else if (hovered) bg = lift_color(bg, c.is_light ? -0.04f : 0.06f);
    bg.w = enabled ? 1.0f : 0.55f;

    const ImVec4 bd = hovered ? c.accent : with_alpha(c.border_subtle, alpha);
    dl->AddRectFilled(p0, p1, ImGui::ColorConvertFloat4ToU32(bg), 5.0f);
    dl->AddRect(p0, p1, ImGui::ColorConvertFloat4ToU32(bd), 5.0f, 0, 1.0f);

    const float cx = 0.5f * (p0.x + p1.x);
    const float cy = 0.5f * (p0.y + p1.y) + 0.5f;
    const float dir = is_redo ? 1.0f : -1.0f;
    const ImU32 stroke = ImGui::ColorConvertFloat4ToU32(with_alpha(hovered ? c.accent : c.text_primary, alpha));

    dl->AddBezierCubic(
        ImVec2(cx - dir * 4.5f, cy + 3.4f),
        ImVec2(cx - dir * 5.4f, cy - 2.4f),
        ImVec2(cx + dir * 0.6f, cy - 3.9f),
        ImVec2(cx + dir * 4.4f, cy - 1.4f),
        stroke, 1.55f);

    const ImVec2 tip(cx + dir * 5.0f, cy - 1.1f);
    dl->AddLine(ImVec2(tip.x - dir * 3.6f, tip.y - 2.4f), tip, stroke, 1.55f);
    dl->AddLine(tip, ImVec2(tip.x - dir * 3.0f, tip.y + 2.7f), stroke, 1.55f);

    ImGui::EndDisabled();
    if (tooltip && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", tooltip);
    }
    return clicked;
}

void studio_section_heading(const StudioThemeState& theme, const char* title) {
    if (theme.fonts.semibold) ImGui::PushFont(theme.fonts.semibold);
    ImGui::TextColored(theme.colors.accent_secondary, "%s", title);
    if (theme.fonts.semibold) ImGui::PopFont();
}

bool begin_studio_card(const StudioThemeState& theme, const char* id, const char* heading) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, theme.colors.bg_card);
    ImGui::PushStyleColor(ImGuiCol_Border, theme.colors.border_subtle);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f, 8.0f));
    const bool open = ImGui::BeginChild(
        id,
        ImVec2(0.0f, 0.0f),
        ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY,
        ImGuiWindowFlags_NoScrollbar);
    if (heading && heading[0] != '\0') {
        studio_section_heading(theme, heading);
        ImGui::Spacing();
    }
    return open;
}

void end_studio_card() {
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
    ImGui::Spacing();
}

} // namespace observe::app

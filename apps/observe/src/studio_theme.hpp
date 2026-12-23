#pragma once

#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <imgui.h>

#include <string>

namespace observe::app {

enum class StudioThemePreset : int {
    ObsidianStudio = 0, // Deep velvet obsidian + warm hairline borders + amber/gold accents
    StudioLight    = 1, // Crisp porcelain ivory + Braun orange accent
    SilverViolet   = 2, // Brushed silver panels + dark OLED viewport + royal violet accent
    FrutigerAero   = 3  // Translucent aqua-sky glass + cyan/emerald accents
};

[[nodiscard]] const char* studio_theme_name(StudioThemePreset preset) noexcept;

struct StudioThemeColors {
    StudioThemePreset preset = StudioThemePreset::ObsidianStudio;
    bool is_light = false;
    bool is_glossy = false;

    ImVec4 bg_deep{};
    ImVec4 bg_panel{};
    ImVec4 bg_card{};
    ImVec4 bg_inset{};
    ImVec4 bg_header{};
    ImVec4 border_subtle{};

    ImVec4 accent{};
    ImVec4 accent_hover{};
    ImVec4 accent_active{};
    ImVec4 accent_secondary{};
    ImVec4 success{};
    ImVec4 warning{};
    ImVec4 danger_bg{};
    ImVec4 danger_fg{};

    ImVec4 text_primary{};
    ImVec4 text_muted{};
    ImVec4 text_on_accent{};

    // 3D viewport palette synchronized with active theme
    glm::vec4 viewport_bg{0.045f, 0.048f, 0.062f, 1.0f};
    glm::vec3 grid_color{0.16f, 0.17f, 0.21f};
};

struct StudioUiFonts {
    ImFont* regular = nullptr;
    ImFont* semibold = nullptr;
    ImFont* small_font = nullptr;
};

struct StudioThemeState {
    StudioThemePreset preset = StudioThemePreset::ObsidianStudio;
    bool has_custom_accent = false;
    ImVec4 custom_accent{1.0f, 0.541f, 0.169f, 1.0f}; // #ff8a2b
    StudioThemeColors colors;
    StudioUiFonts fonts;
};

// Perceived-luminance contrast helper (guarantees sharp text legibility on any accent button).
[[nodiscard]] ImVec4 contrasting_text_for(const ImVec4& bg) noexcept;
[[nodiscard]] ImVec4 lift_color(const ImVec4& c, float delta) noexcept;
[[nodiscard]] ImVec4 blend_color(const ImVec4& a, const ImVec4& b, float t) noexcept;

// Loads crisp multi-weight Segoe UI fonts (Regular, Semibold, Small).
void load_studio_fonts(StudioUiFonts& fonts);

// Computes theme palette tokens and applies clean studio ImGuiStyle + colors.
void apply_studio_theme(StudioThemeState& theme);

// Persists / restores user theme & custom accent in %APPDATA%\Observe\ui_prefs.json.
void load_studio_theme_prefs(StudioThemeState& theme);
void save_studio_theme_prefs(const StudioThemeState& theme);

// ==================== Cohesive Desktop Studio Widgets ====================

// High-contrast primary accent button (uses theme accent + automatic dark/light ink).
bool studio_accent_button(const StudioThemeColors& c, const char* label, const ImVec2& size = ImVec2(0.0f, 0.0f));

// Clean segmented pill toggle button (accent fill when active, calm card surface when inactive).
bool studio_pill_button(const StudioThemeColors& c, const char* label, bool active, bool compact = false);

// Subtle tinted workflow button (elevated surface + crisp colored left indicator bar, no neon glare).
bool studio_step_button(const StudioThemeColors& c,
                        const char* label,
                        const ImVec4& indicator_col,
                        bool active = false,
                        const ImVec2& size = ImVec2(0.0f, 0.0f));

// Refined danger/cancel button (muted crimson surface + soft coral text, never jarring).
bool studio_danger_button(const StudioThemeColors& c,
                          const char* label,
                          const ImVec2& size = ImVec2(0.0f, 0.0f),
                          bool compact = false);

// Crisp vector curved-arrow Undo / Redo icon button (26x22 px) for the studio header.
bool studio_undo_redo_button(const StudioThemeColors& c,
                             const char* id,
                             bool is_redo,
                             bool enabled,
                             const char* tooltip = nullptr);

// Clean semibold section label (uppercase/title accent-secondary).
void studio_section_heading(const StudioThemeState& theme, const char* title);

// Rounded elevated section card (auto-sizing Y) for calm, structured Inspector panels.
bool begin_studio_card(const StudioThemeState& theme, const char* id, const char* heading = nullptr);
void end_studio_card();

} // namespace observe::app

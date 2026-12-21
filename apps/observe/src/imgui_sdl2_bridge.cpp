#include "imgui_sdl2_bridge.hpp"

#include <imgui.h>
#include <imgui_impl_opengl2.h>

namespace observe::app {

namespace {

ImGuiKey sdl_keycode_to_imgui_key(SDL_Keycode key) {
    switch (key) {
        case SDLK_TAB: return ImGuiKey_Tab;
        case SDLK_LEFT: return ImGuiKey_LeftArrow;
        case SDLK_RIGHT: return ImGuiKey_RightArrow;
        case SDLK_UP: return ImGuiKey_UpArrow;
        case SDLK_DOWN: return ImGuiKey_DownArrow;
        case SDLK_PAGEUP: return ImGuiKey_PageUp;
        case SDLK_PAGEDOWN: return ImGuiKey_PageDown;
        case SDLK_HOME: return ImGuiKey_Home;
        case SDLK_END: return ImGuiKey_End;
        case SDLK_INSERT: return ImGuiKey_Insert;
        case SDLK_DELETE: return ImGuiKey_Delete;
        case SDLK_BACKSPACE: return ImGuiKey_Backspace;
        case SDLK_SPACE: return ImGuiKey_Space;
        case SDLK_RETURN: return ImGuiKey_Enter;
        case SDLK_KP_ENTER: return ImGuiKey_KeypadEnter;
        case SDLK_ESCAPE: return ImGuiKey_Escape;
        case SDLK_LCTRL: return ImGuiKey_LeftCtrl;
        case SDLK_RCTRL: return ImGuiKey_RightCtrl;
        case SDLK_LSHIFT: return ImGuiKey_LeftShift;
        case SDLK_RSHIFT: return ImGuiKey_RightShift;
        case SDLK_LALT: return ImGuiKey_LeftAlt;
        case SDLK_RALT: return ImGuiKey_RightAlt;
        case SDLK_a: return ImGuiKey_A;
        case SDLK_b: return ImGuiKey_B;
        case SDLK_c: return ImGuiKey_C;
        case SDLK_d: return ImGuiKey_D;
        case SDLK_e: return ImGuiKey_E;
        case SDLK_f: return ImGuiKey_F;
        case SDLK_g: return ImGuiKey_G;
        case SDLK_h: return ImGuiKey_H;
        case SDLK_i: return ImGuiKey_I;
        case SDLK_j: return ImGuiKey_J;
        case SDLK_k: return ImGuiKey_K;
        case SDLK_l: return ImGuiKey_L;
        case SDLK_m: return ImGuiKey_M;
        case SDLK_n: return ImGuiKey_N;
        case SDLK_o: return ImGuiKey_O;
        case SDLK_p: return ImGuiKey_P;
        case SDLK_q: return ImGuiKey_Q;
        case SDLK_r: return ImGuiKey_R;
        case SDLK_s: return ImGuiKey_S;
        case SDLK_t: return ImGuiKey_T;
        case SDLK_u: return ImGuiKey_U;
        case SDLK_v: return ImGuiKey_V;
        case SDLK_w: return ImGuiKey_W;
        case SDLK_x: return ImGuiKey_X;
        case SDLK_y: return ImGuiKey_Y;
        case SDLK_z: return ImGuiKey_Z;
        case SDLK_0: return ImGuiKey_0;
        case SDLK_1: return ImGuiKey_1;
        case SDLK_2: return ImGuiKey_2;
        case SDLK_3: return ImGuiKey_3;
        case SDLK_4: return ImGuiKey_4;
        case SDLK_5: return ImGuiKey_5;
        case SDLK_6: return ImGuiKey_6;
        case SDLK_7: return ImGuiKey_7;
        case SDLK_8: return ImGuiKey_8;
        case SDLK_9: return ImGuiKey_9;
        case SDLK_MINUS: return ImGuiKey_Minus;
        case SDLK_EQUALS: return ImGuiKey_Equal;
        case SDLK_PLUS: return ImGuiKey_Equal;
        case SDLK_PERIOD: return ImGuiKey_Period;
        case SDLK_COMMA: return ImGuiKey_Comma;
        case SDLK_LEFTBRACKET: return ImGuiKey_LeftBracket;
        case SDLK_RIGHTBRACKET: return ImGuiKey_RightBracket;
        default: return ImGuiKey_None;
    }
}

void update_key_modifiers(SDL_Keymod mod) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddKeyEvent(ImGuiMod_Ctrl, (mod & KMOD_CTRL) != 0);
    io.AddKeyEvent(ImGuiMod_Shift, (mod & KMOD_SHIFT) != 0);
    io.AddKeyEvent(ImGuiMod_Alt, (mod & KMOD_ALT) != 0);
    io.AddKeyEvent(ImGuiMod_Super, (mod & KMOD_GUI) != 0);
}

} // namespace

bool ImGuiSdl2Bridge::init(SDL_Window* window) {
    (void)window;
    ImGuiIO& io = ImGui::GetIO();
    io.BackendPlatformName = "observe_sdl2";
    io.BackendFlags |= ImGuiBackendFlags_HasMouseCursors;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    cursors_[ImGuiMouseCursor_Arrow] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_ARROW);
    cursors_[ImGuiMouseCursor_TextInput] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_IBEAM);
    cursors_[ImGuiMouseCursor_ResizeAll] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_SIZEALL);
    cursors_[ImGuiMouseCursor_ResizeNS] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_SIZENS);
    cursors_[ImGuiMouseCursor_ResizeEW] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_SIZEWE);
    cursors_[ImGuiMouseCursor_ResizeNESW] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_SIZENESW);
    cursors_[ImGuiMouseCursor_ResizeNWSE] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_SIZENWSE);
    cursors_[ImGuiMouseCursor_Hand] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_HAND);
    cursors_[ImGuiMouseCursor_NotAllowed] = SDL_CreateSystemCursor(SDL_SYSTEM_CURSOR_NO);

    last_counter_ = SDL_GetPerformanceCounter();
    SDL_StartTextInput();
    return ImGui_ImplOpenGL2_Init();
}

void ImGuiSdl2Bridge::shutdown() {
    ImGui_ImplOpenGL2_Shutdown();
    SDL_StopTextInput();
    for (SDL_Cursor*& c : cursors_) {
        if (c) {
            SDL_FreeCursor(c);
            c = nullptr;
        }
    }
}

void ImGuiSdl2Bridge::process_event(const SDL_Event& ev) {
    ImGuiIO& io = ImGui::GetIO();
    switch (ev.type) {
        case SDL_MOUSEMOTION:
            io.AddMousePosEvent(static_cast<float>(ev.motion.x), static_cast<float>(ev.motion.y));
            break;
        case SDL_MOUSEBUTTONDOWN:
        case SDL_MOUSEBUTTONUP: {
            int btn = -1;
            if (ev.button.button == SDL_BUTTON_LEFT) btn = 0;
            else if (ev.button.button == SDL_BUTTON_RIGHT) btn = 1;
            else if (ev.button.button == SDL_BUTTON_MIDDLE) btn = 2;
            if (btn >= 0) {
                io.AddMouseButtonEvent(btn, ev.type == SDL_MOUSEBUTTONDOWN);
            }
            break;
        }
        case SDL_MOUSEWHEEL:
            io.AddMouseWheelEvent(static_cast<float>(ev.wheel.x), static_cast<float>(ev.wheel.y));
            break;
        case SDL_TEXTINPUT:
            io.AddInputCharactersUTF8(ev.text.text);
            break;
        case SDL_KEYDOWN:
        case SDL_KEYUP: {
            update_key_modifiers(static_cast<SDL_Keymod>(ev.key.keysym.mod));
            const ImGuiKey key = sdl_keycode_to_imgui_key(ev.key.keysym.sym);
            if (key != ImGuiKey_None) {
                io.AddKeyEvent(key, ev.type == SDL_KEYDOWN);
            }
            break;
        }
        case SDL_WINDOWEVENT:
            if (ev.window.event == SDL_WINDOWEVENT_FOCUS_GAINED) io.AddFocusEvent(true);
            else if (ev.window.event == SDL_WINDOWEVENT_FOCUS_LOST) io.AddFocusEvent(false);
            else if (ev.window.event == SDL_WINDOWEVENT_LEAVE) io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            break;
        default:
            break;
    }
}

void ImGuiSdl2Bridge::new_frame(SDL_Window* window) {
    ImGui_ImplOpenGL2_NewFrame();

    ImGuiIO& io = ImGui::GetIO();
    int w = 1, h = 1;
    int display_w = 1, display_h = 1;
    SDL_GetWindowSize(window, &w, &h);
    SDL_GL_GetDrawableSize(window, &display_w, &display_h);

    io.DisplaySize = ImVec2(static_cast<float>(w > 0 ? w : 1), static_cast<float>(h > 0 ? h : 1));
    if (w > 0 && h > 0) {
        io.DisplayFramebufferScale = ImVec2(
            static_cast<float>(display_w) / static_cast<float>(w),
            static_cast<float>(display_h) / static_cast<float>(h));
    }

    const std::uint64_t now = SDL_GetPerformanceCounter();
    const std::uint64_t freq = SDL_GetPerformanceFrequency();
    const double dt = (last_counter_ > 0 && freq > 0)
        ? static_cast<double>(now - last_counter_) / static_cast<double>(freq)
        : (1.0 / 60.0);
    last_counter_ = now;
    io.DeltaTime = dt > 0.0001 ? static_cast<float>(dt) : (1.0f / 60.0f);

    // Sync native Windows cursor
    const ImGuiMouseCursor cursor = ImGui::GetMouseCursor();
    if (cursor == ImGuiMouseCursor_None || io.MouseDrawCursor) {
        SDL_ShowCursor(SDL_FALSE);
    } else {
        SDL_ShowCursor(SDL_TRUE);
        if (cursor >= 0 && cursor < 9 && cursors_[cursor]) {
            SDL_SetCursor(cursors_[cursor]);
        }
    }

    ImGui::NewFrame();
}

} // namespace observe::app

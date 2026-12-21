#pragma once

#include <SDL2/SDL.h>

#include <cstdint>

namespace observe::app {

class ImGuiSdl2Bridge {
public:
    bool init(SDL_Window* window);
    void shutdown();

    void process_event(const SDL_Event& ev);
    void new_frame(SDL_Window* window);

private:
    std::uint64_t last_counter_ = 0;
    SDL_Cursor* cursors_[9]{};
};

} // namespace observe::app

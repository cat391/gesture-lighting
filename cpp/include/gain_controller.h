#pragma once

#include "image_quality.h"

#include <chrono>
#include <optional>

// Keep one controller per camera. Each camera sees a different part of the room.
class GainController {
public:
    using TimePoint = std::chrono::steady_clock::time_point;

    // Pass the gain reported by the camera. An empty result means leave it alone.
    std::optional<int> update(const ImageQuality& quality, int current_gain, TimePoint captured_at);

private:
    enum class Direction { Hold, Increase, Decrease };

    Direction direction = Direction::Hold;
    std::optional<TimePoint> last_frame;
    std::optional<TimePoint> last_adjustment;
};

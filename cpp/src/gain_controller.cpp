#include "gain_controller.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

using std::nullopt;
using std::optional;

// Recommend a gain for the next frame without changing the camera settings.
optional<int> GainController::update(const ImageQuality& quality, int current_gain,
                                     TimePoint captured_at) {
    using namespace std::chrono_literals;

    constexpr int minimum_gain = 0;
    constexpr int maximum_gain = 255;
    constexpr auto settling_time = 250ms;

    if (current_gain < minimum_gain || current_gain > maximum_gain) {
        throw std::invalid_argument("Expected a C270 gain between 0 and 255.");
    }

    double brightness = quality.brightness;
    if (!std::isfinite(brightness) || brightness < 0 || brightness > 255) {
        throw std::invalid_argument("Expected a brightness between 0 and 255.");
    }

    // Ignore delayed frames and give the previous adjustment time to take effect.
    if (last_frame && captured_at <= *last_frame) {
        return nullopt;
    }
    last_frame = captured_at;

    if (last_adjustment && captured_at - *last_adjustment < settling_time) {
        return nullopt;
    }

    // Normal lighting averaged about 72. Start with a wide range around that
    // reading and stop a little inside it so small fluctuations don't restart us.
    constexpr double start_increasing = 55;
    constexpr double stop_increasing = 65;
    constexpr double stop_decreasing = 85;
    constexpr double start_decreasing = 95;

    if (brightness < start_increasing) {
        direction = Direction::Increase;
    } else if (brightness > start_decreasing) {
        direction = Direction::Decrease;
    } else if (direction == Direction::Increase && brightness >= stop_increasing) {
        direction = Direction::Hold;
    } else if (direction == Direction::Decrease && brightness <= stop_decreasing) {
        direction = Direction::Hold;
    }

    if (direction == Direction::Hold) {
        return nullopt;
    }

    // Take smaller steps as we approach the target to avoid overshooting it.
    int step = (brightness < 35 || brightness > 115) ? 32 : 8;
    int change = direction == Direction::Increase ? step : -step;
    int next_gain = std::clamp(current_gain + change, minimum_gain, maximum_gain);

    if (next_gain == current_gain) {
        direction = Direction::Hold;
        return nullopt;
    }

    last_adjustment = captured_at;
    return next_gain;
}

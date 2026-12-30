#pragma once

#include <chrono>
#include <optional>
#include <string>

// Only a confirmed lowered arm allows another toggle. Missing tracking is Unknown.
enum class ArmPose { Pointing, Lowered, Unknown };

class GestureTracker {
public:
    using TimePoint = std::chrono::steady_clock::time_point;

    // Call once per frame for the same arm. A returned lamp name means
    // "toggle this lamp once". An empty result means no action this frame.
    std::optional<std::string> update(TimePoint captured_at, ArmPose pose,
                                      const std::optional<std::string>& selected_lamp);

private:
    enum class State { Idle, Holding, WaitingForRelease };

    State state = State::Idle;
    std::string target;
    TimePoint hold_started{};
    std::optional<TimePoint> last_frame;
};

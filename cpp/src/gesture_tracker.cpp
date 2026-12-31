#include "gesture_tracker.h"

using std::nullopt;
using std::optional;
using std::string;

using namespace std::chrono_literals;

optional<string> GestureTracker::update(
    TimePoint captured_at, ArmPose pose, const optional<string>& selected_lamp) {
    constexpr auto required_hold = 1500ms;
    constexpr auto maximum_frame_gap = 300ms;

    // A delayed frame must not undo a newer decision or release a locked gesture.
    if (last_frame && captured_at <= *last_frame) {
        return nullopt;
    }

    // Don't count a camera stall as time spent pointing.
    if (last_frame && state == State::Holding && captured_at - *last_frame > maximum_frame_gap) {
        state = State::Idle;
    }
    last_frame = captured_at;

    // After a toggle, wait until we see the arm lower before allowing another.
    if (state == State::WaitingForRelease) {
        if (pose == ArmPose::Lowered) {
            state = State::Idle;
        }
        return nullopt;
    }

    // If we lose track of the arm or the target lamp, cancel the hold.
    if (pose != ArmPose::Pointing || !selected_lamp) {
        state = State::Idle;
        return nullopt;
    }

    // Time spent pointing at one lamp never counts toward another.
    if (state == State::Idle || target != *selected_lamp) {
        target = *selected_lamp;
        hold_started = captured_at;
        state = State::Holding;
        return nullopt;
    }

    // Keep waiting until the user has pointed at the same lamp for 1.5 seconds.
    if (captured_at - hold_started < required_hold) {
        return nullopt;
    }

    state = State::WaitingForRelease;
    return target;
}

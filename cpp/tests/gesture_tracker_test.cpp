#include "gesture_tracker.h"

#include <iostream>

using namespace std::chrono_literals;
using Milliseconds = std::chrono::milliseconds;

const GestureTracker::TimePoint start{};

// Replay a run of frames and check every output, including the silent frames.
bool check_hold(GestureTracker& tracker, Milliseconds first_frame, const std::string& lamp,
                bool expect_toggle) {
    for (auto elapsed = 0ms; elapsed <= 1800ms; elapsed += 100ms) {
        auto time = first_frame + elapsed;
        auto command = tracker.update(start + time, ArmPose::Pointing, lamp);
        std::optional<std::string> expected;
        if (expect_toggle && elapsed == 1500ms) {
            expected = lamp;
        }
        if (command != expected) {
            std::cerr << time.count() << " ms: expected " << expected.value_or("silence")
                      << ", got " << command.value_or("silence") << '\n';
            return false;
        }
    }
    return true;
}

int main() {
    GestureTracker tracker;
    if (!check_hold(tracker, 0ms, "Desk", true)) {
        return 1;
    }

    // Losing the arm, receiving an old release, or changing lamps cannot rearm.
    if (tracker.update(start + 2200ms, ArmPose::Unknown, std::nullopt) ||
        tracker.update(start + 2100ms, ArmPose::Lowered, std::nullopt) ||
        !check_hold(tracker, 2300ms, "Bedside", false)) {
        std::cerr << "Expected the tracker to stay locked.\n";
        return 1;
    }

    if (tracker.update(start + 4200ms, ArmPose::Lowered, std::nullopt) ||
        !check_hold(tracker, 4300ms, "Bedside", true)) {
        std::cerr << "Expected a new gesture after lowering the arm.\n";
        return 1;
    }

    // Each interruption below must discard time accumulated on the first lamp.
    for (ArmPose pose : {ArmPose::Pointing, ArmPose::Unknown, ArmPose::Lowered}) {
        GestureTracker interrupted;
        if (interrupted.update(start, ArmPose::Pointing, "Desk") ||
            interrupted.update(start + 100ms, pose, std::nullopt) ||
            !check_hold(interrupted, 200ms, "Desk", true)) {
            std::cerr << "An interrupted hold should restart.\n";
            return 1;
        }
    }

    GestureTracker switched;
    if (switched.update(start, ArmPose::Pointing, "Desk") ||
        !check_hold(switched, 100ms, "Bedside", true)) {
        std::cerr << "Changing lamps should restart the hold.\n";
        return 1;
    }

    GestureTracker stalled;
    if (stalled.update(start, ArmPose::Pointing, "Desk") ||
        !check_hold(stalled, 2000ms, "Desk", true)) {
        std::cerr << "A camera stall should restart the hold.\n";
        return 1;
    }

    GestureTracker uneven;
    for (auto time : {0ms, 300ms, 550ms, 830ms, 1100ms, 1300ms, 1499ms}) {
        if (uneven.update(start + time, ArmPose::Pointing, "Desk")) {
            std::cerr << "The hold ended before 1500 ms.\n";
            return 1;
        }
    }
    if (uneven.update(start + 1560ms, ArmPose::Pointing, "Desk") != "Desk") {
        std::cerr << "Expected a toggle on the first frame after 1500 ms.\n";
        return 1;
    }
    return 0;
}

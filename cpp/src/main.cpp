#include "gesture_tracker.h"
#include "lamp.h"
#include "lamp_selection.h"
#include "pointing.h"
#include "simulated_lights.h"

#include <iomanip>
#include <iostream>
#include <vector>

// Sample run: simulate someone pointing at a lamp using fixed positions in inches.
int main() {
    // These example coordinates stand in for a single camera frame.
    Vector3 elbow{30, 40, 48};
    Vector3 wrist{36, 48, 48};

    std::optional<Vector3> direction = pointing_direction(elbow, wrist);
    if (!direction.has_value()) {
        std::cerr << "Cannot determine the pointing direction.\n";
        return 1;
    }

    std::cout << "Pointing direction: ("
              << direction->x << ", "
              << direction->y << ", "
              << direction->z << ")\n";

    // Synthetic targets placed ahead, to the side, and behind the wrist.
    const std::vector<Lamp> lamps = {
        {"Dresser", {66, 88, 48}},
        {"Bedside", {76, 18, 48}},
        {"Standing", {15, 20, 48}}
    };

    std::cout << std::fixed << std::setprecision(2);
    for (const Lamp& lamp : lamps) {
        auto angle = angle_to_lamp_degrees(wrist, *direction, lamp);
        std::cout << lamp.name << ": ";
        if (angle) {
            std::cout << *angle << " degrees\n";
        } else {
            std::cout << "unknown angle\n";
        }
    }

    auto selected_lamp = select_lamp(wrist, *direction, lamps);
    if (selected_lamp) {
        std::cout << "Selected lamp: " << *selected_lamp << '\n';
    } else {
        std::cout << "No clear target\n";
    }

    // Keep the tracker and lamp states alive across both gestures.
    using namespace std::chrono_literals;
    GestureTracker tracker;
    SimulatedLights lights(lamps);
    const GestureTracker::TimePoint start{};

    // Point for three seconds, lower the arm for half a second, then point again.
    std::cout << "Simulated lighting:\n";
    for (auto elapsed = 0ms; elapsed <= 5500ms; elapsed += 100ms) {
        if (elapsed >= 3000ms && elapsed < 3500ms) {
            tracker.update(start + elapsed, ArmPose::Lowered, std::nullopt);
            continue;
        }

        auto command = tracker.update(start + elapsed, ArmPose::Pointing, selected_lamp);
        if (command) {
            PowerState state = lights.toggle(*command);
            std::cout << elapsed.count() << " ms: " << *command
                      << (state == PowerState::On ? " ON" : " OFF") << '\n';
        }
    }
    return 0;
}

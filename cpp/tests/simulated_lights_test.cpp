#include "simulated_lights.h"

#include <iostream>
#include <stdexcept>

int main() {
    const Lamp desk{"Desk", {10, 20, 30}};
    const Lamp bedside{"Bedside", {40, 50, 60}};
    SimulatedLights lights({desk, bedside});

    if (lights.power_state("Desk") != PowerState::Off ||
        lights.power_state("Bedside") != PowerState::Off) {
        std::cerr << "Both lamps should start off.\n";
        return 1;
    }

    if (lights.toggle("Desk") != PowerState::On ||
        lights.power_state("Desk") != PowerState::On ||
        lights.power_state("Bedside") != PowerState::Off) {
        std::cerr << "Only the desk lamp should be on.\n";
        return 1;
    }

    lights.toggle("Bedside");
    if (lights.toggle("Desk") != PowerState::Off ||
        lights.power_state("Desk") != PowerState::Off ||
        lights.power_state("Bedside") != PowerState::On) {
        std::cerr << "Turning off the desk lamp should leave the bedside lamp on.\n";
        return 1;
    }

    try {
        lights.toggle("Unknown");
        std::cerr << "An unknown lamp should be rejected.\n";
        return 1;
    } catch (const std::out_of_range&) {
        // The controller only accepts lamps supplied at construction.
    }

    for (const Lamp& invalid : {desk, Lamp{"", {0, 0, 0}}}) {
        try {
            SimulatedLights invalid_lights({desk, invalid});
            std::cerr << "Duplicate and empty names should be rejected.\n";
            return 1;
        } catch (const std::invalid_argument&) {
            // Invalid configurations are rejected before any gestures arrive.
        }
    }
    return 0;
}

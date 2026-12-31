#include "simulated_lights.h"

#include <stdexcept>

using std::string;

// Start every lamp off and reject empty or duplicate names.
SimulatedLights::SimulatedLights(const std::vector<Lamp>& lamps) {
    for (const Lamp& lamp : lamps) {
        if (lamp.name.empty() || states.count(lamp.name) != 0) {
            throw std::invalid_argument("Lamp names must be nonempty and unique");
        }
        states.emplace(lamp.name, PowerState::Off);
    }
}

// Return the current power state or throw if the lamp name is unknown.
PowerState SimulatedLights::power_state(const string& name) const {
    return states.at(name);
}

// Flip the named lamp on or off and return its new state.
PowerState SimulatedLights::toggle(const string& name) {
    PowerState& state = states.at(name);
    if (state == PowerState::Off) {
        state = PowerState::On;
    } else {
        state = PowerState::Off;
    }
    return state;
}

#include "simulated_lights.h"

#include <stdexcept>

SimulatedLights::SimulatedLights(const std::vector<Lamp>& lamps) {
    for (const Lamp& lamp : lamps) {
        if (lamp.name.empty() || states.count(lamp.name) != 0) {
            throw std::invalid_argument("Lamp names must be nonempty and unique");
        }
        states.emplace(lamp.name, PowerState::Off);
    }
}

PowerState SimulatedLights::power_state(const std::string& name) const {
    return states.at(name);
}

PowerState SimulatedLights::toggle(const std::string& name) {
    // at() rejects unknown names. Using [] would silently create another lamp.
    PowerState& state = states.at(name);
    if (state == PowerState::Off) {
        state = PowerState::On;
    } else {
        state = PowerState::Off;
    }
    return state;
}

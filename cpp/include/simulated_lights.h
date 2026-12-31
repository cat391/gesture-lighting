#pragma once

#include "lamp.h"

#include <map>
#include <string>
#include <vector>

enum class PowerState { Off, On };

class SimulatedLights {
public:
    // Each lamp needs a unique name so a command can identify exactly one light.
    explicit SimulatedLights(const std::vector<Lamp>& lamps);

    PowerState power_state(const std::string& name) const;
    PowerState toggle(const std::string& name);

private:
    std::map<std::string, PowerState> states;
};

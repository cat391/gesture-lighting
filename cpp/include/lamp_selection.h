#pragma once

#include "lamp.h"

#include <optional>
#include <string>
#include <vector>

// Return the name of a clear target for this frame, or no value if unsure.
// Each lamp should have a unique name.
std::optional<std::string> select_lamp(Vector3 wrist, Vector3 direction,
                                       const std::vector<Lamp>& lamps);

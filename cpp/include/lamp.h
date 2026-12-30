#pragma once

#include "pointing.h"

#include <string>

struct Lamp {
    std::string name;
    Vector3 position;  // Target point in room coordinates, in inches.
};

// Measure the angle at the wrist, from the pointing direction to the lamp.
// A lamp directly ahead is 0 degrees. A lamp directly behind is 180 degrees.
std::optional<double> angle_to_lamp_degrees(Vector3 wrist, Vector3 direction, const Lamp& lamp);

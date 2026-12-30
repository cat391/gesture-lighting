#pragma once

#include <optional>

struct Vector3 {
    double x;
    double y;
    double z;
};

// Both joints must be in the same room coordinate system, in inches.
// Returns a unit vector pointing past the wrist, or no value for invalid joints.
std::optional<Vector3> pointing_direction(Vector3 elbow, Vector3 wrist);

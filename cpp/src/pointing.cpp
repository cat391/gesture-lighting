#include "pointing.h"

#include <cmath>

std::optional<Vector3> pointing_direction(Vector3 elbow, Vector3 wrist) {
    // Subtract in this order so the direction goes from the elbow to the hand.
    Vector3 forearm{
        wrist.x - elbow.x,
        wrist.y - elbow.y,
        wrist.z - elbow.z
    };

    double length = std::hypot(forearm.x, forearm.y, forearm.z);

    // Match the simulator's minimum distance for calculating a pointing direction.
    constexpr double minimum_length_inches = 1e-10;
    if (!std::isfinite(length) || length <= minimum_length_inches) {
        return std::nullopt;
    }

    // Normalize the forearm vector to keep its direction and give it a length of 1.
    return Vector3{
        forearm.x / length,
        forearm.y / length,
        forearm.z / length
    };
}

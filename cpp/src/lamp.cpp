#include "lamp.h"

#include <cmath>

std::optional<double> angle_to_lamp_degrees(Vector3 wrist, Vector3 direction, const Lamp& lamp) {
    // The same calculation that points from elbow to wrist also works from wrist to lamp.
    auto bearing = pointing_direction(wrist, lamp.position);
    if (!bearing) {
        return std::nullopt;
    }

    double length = std::hypot(direction.x, direction.y, direction.z);
    if (!std::isfinite(length) || length == 0.0) {
        return std::nullopt;
    }

    Vector3 aim{direction.x / length, direction.y / length, direction.z / length};

    // For two unit vectors, the dot product is the cosine of their angle.
    double cosine = aim.x * bearing->x + aim.y * bearing->y + aim.z * bearing->z;

    // The cross product's length gives the sine. Using both values keeps small
    // angles accurate when the user points almost exactly at a lamp.
    Vector3 cross{
        aim.y * bearing->z - aim.z * bearing->y,
        aim.z * bearing->x - aim.x * bearing->z,
        aim.x * bearing->y - aim.y * bearing->x
    };
    double sine = std::hypot(cross.x, cross.y, cross.z);

    const double degrees_per_radian = 180.0 / std::acos(-1.0);
    return std::atan2(sine, cosine) * degrees_per_radian;
}

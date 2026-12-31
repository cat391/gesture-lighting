#include "lamp_selection.h"

#include <limits>

using std::nullopt;
using std::optional;
using std::string;
using std::vector;

optional<string> select_lamp(Vector3 wrist, Vector3 direction,
                             const vector<Lamp>& lamps) {
    // The closest lamp must be within 15 degrees of where you're pointing
    // and at least 5 degrees closer to your aim than the next closest lamp.
    constexpr double maximum_angle_degrees = 15.0;
    constexpr double minimum_lead_degrees = 5.0;
    constexpr double rounding_tolerance = 1e-9;

    optional<string> best_name;
    double best_angle = std::numeric_limits<double>::infinity();
    double second_best_angle = std::numeric_limits<double>::infinity();

    for (const Lamp& lamp : lamps) {
        auto angle = angle_to_lamp_degrees(wrist, direction, lamp);
        if (!angle || *angle >= 90.0) {
            continue;
        }

        if (*angle < best_angle) {
            // This lamp is closest to our aim so far. Move the old best angle into second place before replacing it.
            second_best_angle = best_angle;
            best_angle = *angle;
            best_name = lamp.name;
        } else if (*angle < second_best_angle) {
            // Only the second-smallest angle needs updating.
            second_best_angle = *angle;
        }
    }

    // Check the 15-degree limit after ranking because a lamp just outside it
    // can still make it unclear which lamp you're pointing at.
    if (!best_name || best_angle > maximum_angle_degrees + rounding_tolerance) {
        return nullopt;
    }

    // If the angles are 14 and 17 degrees, the gap is only 3 degrees.
    // That's less than 5 degrees, so we select neither lamp.
    // With just one valid lamp, the gap is infinite and this check passes.
    double lead = second_best_angle - best_angle;
    if (lead < minimum_lead_degrees - rounding_tolerance) {
        return nullopt;
    }

    return best_name;
}

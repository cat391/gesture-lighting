#include "lamp_selection.h"

#include <limits>

std::optional<std::string> select_lamp(Vector3 wrist, Vector3 direction,
                                       const std::vector<Lamp>& lamps) {
    // Start with the same provisional thresholds as the Python simulator.
    constexpr double maximum_angle_degrees = 15.0;
    constexpr double minimum_lead_degrees = 5.0;
    constexpr double rounding_tolerance = 1e-9;

    std::optional<std::string> best_name;
    double best_angle = std::numeric_limits<double>::infinity();
    double second_best_angle = std::numeric_limits<double>::infinity();

    for (const Lamp& lamp : lamps) {
        auto angle = angle_to_lamp_degrees(wrist, direction, lamp);
        if (!angle || *angle >= 90.0) {
            continue;
        }

        if (*angle < best_angle) {
            // The previous leader is now the runner-up.
            second_best_angle = best_angle;
            best_angle = *angle;
            best_name = lamp.name;
        } else if (*angle < second_best_angle) {
            second_best_angle = *angle;
        }
    }

    // Rank first. A lamp at 17 degrees can still make a 14-degree target ambiguous.
    if (!best_name || best_angle > maximum_angle_degrees + rounding_tolerance) {
        return std::nullopt;
    }

    // With only one valid lamp, the runner-up stays at infinity and this check passes.
    double lead = second_best_angle - best_angle;
    if (lead < minimum_lead_degrees - rounding_tolerance) {
        return std::nullopt;
    }

    return best_name;
}

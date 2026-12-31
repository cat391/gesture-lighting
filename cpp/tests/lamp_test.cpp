#include "lamp.h"

#include <cmath>
#include <iostream>
#include <limits>

using std::cerr;

int main() {
    const Vector3 wrist{10, 20, 30};
    const Vector3 direction{1, 0, 0};

    struct AngleCase {
        Lamp lamp;
        double expected_degrees;
    };

    const AngleCase cases[] = {
        {{"Ahead", {20, 20, 30}}, 0},
        {{"Farther ahead", {100, 20, 30}}, 0},
        {{"Above and ahead", {20, 20, 40}}, 45},
        {{"To the side", {10, 40, 30}}, 90},
        {{"Behind", {0, 20, 30}}, 180}
    };

    for (const AngleCase& test : cases) {
        auto angle = angle_to_lamp_degrees(wrist, direction, test.lamp);
        if (!angle || !std::isfinite(*angle) || std::abs(*angle - test.expected_degrees) > 1e-9) {
            cerr << test.lamp.name << " should be " << test.expected_degrees << " degrees\n";
            return 1;
        }
    }

    Lamp missing{"Missing", {0, 0, std::numeric_limits<double>::quiet_NaN()}};
    if (angle_to_lamp_degrees(wrist, direction, {"At wrist", wrist}) ||
        angle_to_lamp_degrees(wrist, direction, missing) ||
        angle_to_lamp_degrees(wrist, {0, 0, 0}, cases[0].lamp)) {
        cerr << "Invalid geometry should have no angle.\n";
        return 1;
    }

    return 0;
}

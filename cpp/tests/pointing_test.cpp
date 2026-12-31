#include "pointing.h"

#include <cmath>
#include <iostream>
#include <limits>

using std::cerr;

bool nearly_equal(double actual, double expected) {
    return std::abs(actual - expected) < 1e-9;
}

int main() {
    Vector3 elbow{10, 20, 30};
    Vector3 wrist{13, 16, 42};

    // The displacement is (3, -4, 12), which has length 13.
    auto direction = pointing_direction(elbow, wrist);
    if (!direction || !nearly_equal(direction->x, 3.0 / 13.0)
                   || !nearly_equal(direction->y, -4.0 / 13.0)
                   || !nearly_equal(direction->z, 12.0 / 13.0)) {
        cerr << "Expected a unit vector from elbow to wrist.\n";
        return 1;
    }

    if (pointing_direction(elbow, elbow)) {
        cerr << "Overlapping joints should have no direction.\n";
        return 1;
    }

    wrist.z = std::numeric_limits<double>::quiet_NaN();
    if (pointing_direction(elbow, wrist)) {
        cerr << "A missing coordinate should invalidate the direction.\n";
        return 1;
    }

    return 0;
}

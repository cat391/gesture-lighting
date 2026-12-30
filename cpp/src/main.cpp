#include "pointing.h"

#include <iostream>

int main() {
    // Sample joint positions in inches until we have live camera measurements.
    Vector3 elbow{30, 40, 48};
    Vector3 wrist{36, 48, 48};

    std::optional<Vector3> direction = pointing_direction(elbow, wrist);
    if (!direction.has_value()) {
        std::cerr << "Cannot determine the pointing direction.\n";
        return 1;
    }

    std::cout << "Pointing direction: ("
              << direction->x << ", "
              << direction->y << ", "
              << direction->z << ")\n";
    return 0;
}

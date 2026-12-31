#include "lamp_selection.h"

#include <cmath>
#include <iostream>

using std::cerr;
using std::nullopt;
using std::optional;
using std::string;
using std::vector;

// With the wrist at the origin and the arm pointing along +X, we can place
// each lamp at a known angle without hard-coding rounded coordinates.
Lamp lamp_at(string name, double degrees) {
    double radians = degrees * std::acos(-1.0) / 180.0;
    return {name, {100 * std::cos(radians), 100 * std::sin(radians), 0}};
}

int main() {
    const Vector3 wrist{0, 0, 0};
    const Vector3 direction{1, 0, 0};

    struct SelectionCase {
        string description;
        vector<Lamp> lamps;
        optional<string> expected;
    };

    const SelectionCase cases[] = {
        {"Empty room", {}, nullopt},
        {"One lamp at the limit", {lamp_at("Desk", 15)}, "Desk"},
        {"Outside the limit", {lamp_at("Desk", 15.1)}, nullopt},
        {"No lamp ahead", {lamp_at("Side", 90), lamp_at("Back", 180)}, nullopt},
        {"Exact minimum lead", {lamp_at("A", 20), lamp_at("B", 15)}, "B"},
        {"Close runner-up outside the limit", {lamp_at("A", 14), lamp_at("B", 17)}, nullopt},
        {"Equal angles", {lamp_at("A", 3), lamp_at("B", -3)}, nullopt},
        {"New leader too close", {lamp_at("A", 6), lamp_at("B", 4)}, nullopt},
        {"Late runner-up", {lamp_at("A", 4), lamp_at("B", 25), lamp_at("C", 6)}, nullopt},
        {"Clear winner", {lamp_at("A", 30), lamp_at("B", 2), lamp_at("C", 9)}, "B"},
        {"Ignore missing bearing", {{"At wrist", wrist}, lamp_at("Desk", 0)}, "Desk"}
    };

    for (const SelectionCase& test : cases) {
        auto result = select_lamp(wrist, direction, test.lamps);
        if (result != test.expected) {
            cerr << test.description << ": expected " << test.expected.value_or("none")
                 << ", got " << result.value_or("none") << '\n';
            return 1;
        }
    }

    if (select_lamp(wrist, {0, 0, 0}, {lamp_at("Desk", 0)})) {
        cerr << "A missing direction should never select a lamp.\n";
        return 1;
    }
    return 0;
}

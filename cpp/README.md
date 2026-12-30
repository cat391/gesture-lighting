# Gesture Lighting in C++

Run these commands from the `cpp` directory with CMake and a C++17 compiler installed.

```sh
cmake -S . -B build
cmake --build build
./build/gesture_lighting
```

The first command configures the build. The second compiles and links the program.
After editing a source file, repeat the last two commands. Generated files stay in
`build/`, which Git ignores.

## Follow the pointing calculation

Start in `src/main.cpp`. The sample wrist is 6 inches farther along X and 8 inches
farther along Y than the elbow. The height stays the same. The forearm length is
10 inches, so dividing each component by 10 gives `(0.6, 0.8, 0)`.

In `include/pointing.h`, `std::optional<Vector3>` means the function can return
either a vector or no value. In `src/pointing.cpp`, we return `std::nullopt` when
the coordinates are unusable. The caller checks `has_value()` before accessing
the components with `->`. The optional stores the vector itself. There is no
memory to free.

Run the tests after building.

```sh
(cd build && ctest --output-on-failure)
```

## Measure the angle to each lamp

The demo uses synthetic positions so the answers are easy to check. From the
wrist at (36, 48, 48), the dresser is (30, 40, 0) inches away. Dividing by
its distance of 50 inches gives (0.6, 0.8, 0), exactly the pointing direction.
The angle is therefore zero. The bedside lamp is 90 degrees to the side and
the standing lamp is 180 degrees behind the wrist.

In `src/main.cpp`, the loop `for (const Lamp& lamp : lamps)` visits each lamp.
The reference (`&`) lets the loop use the existing lamp without copying its
name, and `const` prevents changes through that reference.

In `src/lamp.cpp`, the dot product tells us how closely the directions align.
The cross product gives us the sine of the angle through its length.
`std::atan2` combines the two into an angle in radians, which we convert to
degrees. An empty optional means the angle is unknown. A value of zero is
a valid measurement and means perfect alignment.

## Choose a lamp for one frame

In `src/main.cpp`, `std::vector<Lamp>` holds the lamps. Unlike the previous
fixed-size array, a vector can grow as we load lamps from a room configuration.
Passing it as `const std::vector<Lamp>&` lets the selector read the whole
collection without copying or changing it.

In `src/lamp_selection.cpp`, we keep the two smallest angles as we walk through
the lamps once. The smaller the angle, the closer the lamp is to the pointing
direction. Invalid angles and lamps at or behind 90 degrees are skipped.

| Best angle | Second angle | Result |
| --- | --- | --- |
| 4° | 12° | Select the first lamp. Its lead is 8°. |
| 14° | 17° | No selection. The lead is only 3°. |
| 15° | 20° | Select the first lamp. Both limits are inclusive. |
| 16° | 40° | No selection. Even the closest lamp is too far off. |

The 15° cutoff and 5° lead come from the simulator and still need testing
with real gestures. A selection describes one frame. It does not toggle a light.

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

## Turn a series of frames into one command

Create one `GestureTracker` outside the frame loop. Its private members remember
the current lamp and when the hold began. Creating it inside the loop would
erase that history on every frame.

| State | What happens next |
| --- | --- |
| Idle | A clear target starts a hold. |
| Holding | Stay on the same lamp for 1.5 seconds to issue one command. Switching lamps starts a fresh hold. Losing the target cancels it. |
| WaitingForRelease | Ignore every target until the pose detector confirms a lowered arm. |


`std::chrono::steady_clock` measures elapsed time independently of wall clock
adjustments. Pass the capture timestamp to `update` so the tests can replay
frames without waiting. Duplicate and older frames are ignored. A gap over
300 ms restarts a pending hold. This provisional limit allows some variation
around the 200 ms frame interval at our goal of five frames per second.

The tracker takes a confirmed `ArmPose::Lowered` as input. Detecting that
pose from camera images is still future work. If the arm disappears, send
`ArmPose::Unknown` so tracking loss cannot enable a second toggle.

## Simulate lamp power

Run `./build/gesture_lighting` from `cpp/`. The demo points at the dresser,
lowers the arm at 3000 ms and starts pointing again at 3500 ms.

```text
Simulated lighting:
1500 ms: Dresser ON
5000 ms: Dresser OFF
```

The constructor `SimulatedLights lights(lamps);` creates a map from each unique
lamp name to its power state. Every lamp starts off on each run. The states
live in memory and no commands go to physical devices.

In `src/simulated_lights.cpp`, the reference in `PowerState& state = states.at(name);`
lets the function change the stored value. Without the ampersand, it would
change a temporary local copy. An unknown name throws `std::out_of_range`.

The gesture tracker decides when to issue a command. Only the controller knows
whether the lamp is on. A future smart plug controller can handle the same
command without changing how we recognize a gesture.

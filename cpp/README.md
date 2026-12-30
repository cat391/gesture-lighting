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

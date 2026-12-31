# Gesture Lighting

Simulates toggling a lamp after a 1.5-second pointing gesture. No hardware required.

## Build, run and test

Run from `cpp/` with CMake 3.16+ and a C++17 compiler.

```sh
cmake -S . -B build
cmake --build build
./build/gesture_lighting
(cd build && ctest --output-on-failure)
```

## Optional OpenCV check

If OpenCV is missing, install it with Miniforge and repeat the build steps.

```sh
~/miniforge3/bin/mamba create --prefix "$PWD/.opencv-env" -c conda-forge "libopencv>=4.10,<5"
```

Run `./build/opencv_check` to test image processing without opening a camera.

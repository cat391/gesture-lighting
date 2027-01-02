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

## Pose model check

Requires OpenCV DNN. Download the two [OpenCV Zoo](https://github.com/opencv/opencv_zoo)
MediaPipe models into `build/models` and run them on a synthetic frame without a camera.

```sh
cmake --build build --target fetch_pose_models
./build/pose_check build/models
```

## Camera viewer

Requires OpenCV with HighGUI. Run from `cpp/`.

```sh
./build/camera_viewer --demo  # Synthetic preview, no camera access
./build/camera_viewer 0       # Open camera index 0
./build/camera_viewer 0 1     # Show two cameras side by side
```

After fetching the models, use `--pose` to show skeletons. Teal marks your left
side and orange marks your right. The viewer hides uncertain joints.

```sh
./build/camera_viewer 0 --pose build/models
./build/camera_viewer 0 1 --pose build/models
```

The paired preview shows capture FPS per camera and processed pairs per second
in pose mode. The terminal counts detections per view and in both views together.
Frames must arrive within 25 ms of each other. This measures arrival time, not exposure time.

Camera indices vary. Check the feeds before assuming which cameras you opened.
Press **Q** or **Esc** to exit. No video is saved.

On macOS with two Logitech C270s, run `./build/camera_viewer 0 1 --adaptive`
to adjust gain independently. You can also append `--adaptive` to the paired pose command.
Use Q, Esc or Ctrl+C to exit and restore the original camera settings.

## Camera diagnostics

Run `./build/camera_diagnostics 0 1 60` to measure both cameras for 60 seconds
after a two-second warmup. No images are saved.

Skipped frames were overwritten before the app read them. Rejected frames
missed the 25 ms pairing limit. The report shows brightness from 0 to 255
and the 95th percentile (p95) of frame intervals and matched arrival gaps.

For a lighting comparison, keep the cameras and screen brightness fixed.
Repeat the same run under normal lighting, each lamp alone, and all lights off.
Contrast is the standard deviation of grayscale values within a frame.
Near-black pixels have values below 16 on the 0–255 scale.

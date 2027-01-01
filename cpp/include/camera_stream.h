#pragma once

#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

struct CameraFrame {
    cv::Mat image;
    // When OpenCV finished reading the image, so we can tell how old it is.
    std::chrono::steady_clock::time_point received_at;
    // The capture rate stays at zero until the first second of measurements.
    double fps = 0;

    // A gap in these numbers means the worker replaced a frame before we read it.
    std::uint64_t sequence = 0;
};

// Read frames in the background so the preview can always pick up the newest one.
class CameraStream {
public:
    explicit CameraStream(int index, int backend = cv::CAP_ANY);
    ~CameraStream();

    // Each frame can be taken once. An empty result means no new frame yet.
    std::optional<CameraFrame> take_latest();

private:
    void capture();

    int index;
    cv::VideoCapture camera;
    std::thread worker;
    std::atomic<bool> stopping{false};

    // The worker and take_latest() share access to both the frame and any error.
    std::mutex mutex;
    std::optional<CameraFrame> latest;
    std::string error;
};

#pragma once

#include <opencv2/videoio.hpp>

#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

struct CameraFrame {
    cv::Mat image;
    std::chrono::steady_clock::time_point received_at;
    double fps = 0;
};

class CameraStream {
public:
    explicit CameraStream(int index);
    ~CameraStream();

    // Each frame can be taken once. An empty result means no new frame yet.
    std::optional<CameraFrame> take_latest();

private:
    void capture();

    int index;
    cv::VideoCapture camera;
    std::thread worker;
    std::atomic<bool> stopping{false};

    std::mutex mutex;
    std::optional<CameraFrame> latest;
    std::string error;
};

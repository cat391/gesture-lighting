#include "camera_stream.h"

#include <stdexcept>
#include <utility>

using std::lock_guard;
using std::runtime_error;
using std::to_string;
using Clock = std::chrono::steady_clock;

CameraStream::CameraStream(int index) : index(index) {
    if (!camera.open(index)) {
        throw runtime_error("Cannot open camera " + to_string(index));
    }
    camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
    worker = std::thread(&CameraStream::capture, this);
}

CameraStream::~CameraStream() {
    // Wait for the last read to finish before OpenCV releases the camera.
    stopping = true;
    worker.join();
}

void CameraStream::capture() {
    using namespace std::chrono_literals;
    try {
        auto sample_start = Clock::now();
        int count = 0;
        double fps = 0;

        while (!stopping) {
            CameraFrame frame;
            if (!camera.read(frame.image) || frame.image.empty()) {
                throw runtime_error("No image received");
            }
            frame.received_at = Clock::now();
            ++count;
            std::chrono::duration<double> elapsed = frame.received_at - sample_start;
            if (elapsed >= 1s) {
                fps = count / elapsed.count();
                count = 0;
                sample_start = frame.received_at;
            }
            frame.fps = fps;

            // Keep only the newest frame so a slow preview can't build up a backlog.
            lock_guard lock(mutex);
            latest = std::move(frame);
        }
    } catch (const std::exception& failure) {
        lock_guard lock(mutex);
        error = "Camera " + to_string(index) + ": " + failure.what();
    }
}

std::optional<CameraFrame> CameraStream::take_latest() {
    lock_guard lock(mutex);
    if (!error.empty()) {
        throw runtime_error(error);
    }
    return std::exchange(latest, std::nullopt);
}

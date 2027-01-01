#include "camera_stream.h"

#include <stdexcept>
#include <utility>

using std::lock_guard;
using std::runtime_error;
using std::to_string;
using Clock = std::chrono::steady_clock;

// Open the requested camera, ask for 720p, and start reading frames in the background.
CameraStream::CameraStream(int index, int backend) : index(index) {
    if (!camera.open(index, backend)) {
        throw runtime_error("Cannot open camera " + to_string(index));
    }

    camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    worker = std::thread(&CameraStream::capture, this);
}

// Stop the capture thread before the camera is released.
CameraStream::~CameraStream() {
    stopping = true;

    // The worker may still be in the middle of reading a frame.
    worker.join();
}

// Read frames on the worker thread and track how fast the camera delivers them.
void CameraStream::capture() {
    using namespace std::chrono_literals;

    try {
        auto sample_start = Clock::now();
        std::uint64_t sequence = 0;
        int count = 0;
        double fps = 0;

        while (!stopping) {
            CameraFrame frame;
            if (!camera.read(frame.image) || frame.image.empty()) {
                throw runtime_error("No image received");
            }

            frame.received_at = Clock::now();
            frame.sequence = ++sequence;
            ++count;
            std::chrono::duration<double> elapsed = frame.received_at - sample_start;

            if (elapsed >= 1s) {
                // Use the actual elapsed time since a frame can arrive just past one second.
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
        // Save the error so the caller can handle it on the next call to take_latest().
        lock_guard lock(mutex);
        error = "Camera " + to_string(index) + ": " + failure.what();
    }
}

// Return the newest unread frame, or report a capture error if the worker stopped.
std::optional<CameraFrame> CameraStream::take_latest() {
    lock_guard lock(mutex);

    if (!error.empty()) {
        throw runtime_error(error);
    }

    // Clear the slot as we take the frame so we never return the same image twice.
    return std::exchange(latest, std::nullopt);
}

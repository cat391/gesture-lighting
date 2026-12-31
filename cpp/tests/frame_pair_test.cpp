#include "frame_pair.h"

#include <iostream>

using namespace std::chrono_literals;
using std::cerr;
using std::optional;

// Replay two cameras' arrival times without opening either camera.
int main() {
    const std::chrono::steady_clock::time_point start{};
    optional<CameraFrame> left_frame = CameraFrame{{}, start};
    optional<CameraFrame> right_frame;

    if (match_frames(left_frame, right_frame) || !left_frame) {
        cerr << "Keep the first frame while waiting for its partner.\n";
        return 1;
    }

    // The right frame arrives 1 ms past the limit. Keep it for the next attempt.
    right_frame = CameraFrame{{}, start + 26ms};

    if (match_frames(left_frame, right_frame) || left_frame || !right_frame) {
        cerr << "Only the older left frame should be discarded.\n";
        return 1;
    }

    // By the time the left camera sends another image, the right frame is 34 ms old.
    left_frame = CameraFrame{{}, start + 60ms};

    if (match_frames(left_frame, right_frame) || !left_frame || right_frame) {
        cerr << "Only the older right frame should be discarded.\n";
        return 1;
    }

    // The frames at 60 ms and 85 ms are exactly 25 ms apart.
    right_frame = CameraFrame{{}, start + 85ms};
    auto pair = match_frames(left_frame, right_frame);

    if (!pair || pair->left.received_at != start + 60ms ||
        pair->right.received_at != start + 85ms) {
        cerr << "Frames exactly 25 ms apart should be paired.\n";
        return 1;
    }

    if (left_frame || right_frame) {
        cerr << "Both cameras should be ready for new frames after a match.\n";
        return 1;
    }

    return 0;
}

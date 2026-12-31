#include "frame_pair.h"

#include <iostream>

using namespace std::chrono_literals;
using std::cerr;
using std::optional;

int main() {
    const std::chrono::steady_clock::time_point start{};
    optional<CameraFrame> left = CameraFrame{{}, start};
    optional<CameraFrame> right;

    if (match_frames(left, right) || !left) {
        cerr << "Keep the first frame while waiting for its partner.\n";
        return 1;
    }
    right = CameraFrame{{}, start + 26ms};
    if (match_frames(left, right) || left || !right) {
        cerr << "Only the older left frame should be discarded.\n";
        return 1;
    }
    left = CameraFrame{{}, start + 60ms};
    if (match_frames(left, right) || !left || right) {
        cerr << "Only the older right frame should be discarded.\n";
        return 1;
    }
    right = CameraFrame{{}, start + 85ms};
    auto pair = match_frames(left, right);
    if (!pair || pair->left.received_at != start + 60ms ||
        pair->right.received_at != start + 85ms || left || right) {
        cerr << "A pair at the 25 ms limit should be accepted exactly once.\n";
        return 1;
    }
    return 0;
}

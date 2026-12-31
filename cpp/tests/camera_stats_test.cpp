#include "camera_stats.h"

#include <iostream>
#include <stdexcept>

using std::cerr;
using namespace std::chrono_literals;

// A single pixel of known brightness is enough to test a camera measurement.
CameraFrame sample_frame(int brightness, int sequence, std::chrono::milliseconds elapsed) {
    CameraFrame frame;
    frame.image = cv::Mat(1, 1, CV_8UC3, cv::Scalar::all(brightness));
    frame.received_at = std::chrono::steady_clock::time_point{} + elapsed;
    frame.sequence = sequence;
    return frame;
}

int main() {
    // Start partway through the stream so warmup frames don't count as losses.
    CameraStats stats;
    stats.record(sample_frame(0, 60, 0ms));
    stats.record(sample_frame(120, 61, 33ms));
    stats.record(sample_frame(255, 64, 133ms));

    if (stats.frames_read != 3 || stats.frames_skipped != 2) {
        cerr << "Only frames 62 and 63 were skipped.\n";
        return 1;
    }

    auto intervals = summarize(stats.intervals_ms);
    if (intervals.mean != 66.5 || intervals.maximum != 100) {
        cerr << "Expected intervals of 33 and 100 ms.\n";
        return 1;
    }

    if (summarize(stats.brightness).mean != 125) {
        cerr << "The mean of 0, 120 and 255 should be 125.\n";
        return 1;
    }

    // One long delay out of twenty should affect the maximum but leave p95 at 3 ms.
    std::vector<double> gaps(20, 3.0);
    gaps.front() = 24.0;
    auto timing = summarize(gaps);

    if (timing.p95 != 3 || timing.maximum != 24 || gaps.front() != 24) {
        cerr << "Check the percentile and preserve the original sample order.\n";
        return 1;
    }

    try {
        summarize({});
        cerr << "An empty run has no average.\n";
        return 1;
    } catch (const std::invalid_argument&) {
        // Empty input must be rejected before we divide by the sample count.
    }

    return 0;
}

#include "camera_stats.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>

// Measure every frame we pick up, including frames that won't find a partner.
void CameraStats::record(const CameraFrame& frame) {
    if (frames_read > 0) {
        frames_skipped += frame.sequence - last_sequence - 1;

        std::chrono::duration<double, std::milli> interval = frame.received_at - last_arrival;
        intervals_ms.push_back(interval.count());
    }

    last_sequence = frame.sequence;
    last_arrival = frame.received_at;
    resolution = frame.image.size();
    ++frames_read;

    // Average grayscale brightness runs from 0 (black) to 255 (white).
    cv::Mat grayscale;
    cv::cvtColor(frame.image, grayscale, cv::COLOR_BGR2GRAY);
    brightness.push_back(cv::mean(grayscale)[0]);
}

// Sort a copy so the original measurements stay in the order they arrived.
Summary summarize(std::vector<double> samples) {
    if (samples.empty()) {
        throw std::invalid_argument("No samples to summarize.");
    }

    double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    std::sort(samples.begin(), samples.end());

    // The 95th percentile leaves the highest 5% of samples above it.
    auto p95_index = samples.size() - 1 - samples.size() / 20;
    return {sum / samples.size(), samples[p95_index], samples.back()};
}

#pragma once

#include "camera_stream.h"

#include <vector>

// Keep the measurements for one run without storing any images.
struct CameraStats {
    void record(const CameraFrame& frame);

    cv::Size resolution;
    std::uint64_t frames_read = 0;
    std::uint64_t frames_skipped = 0;
    std::vector<double> intervals_ms;
    std::vector<double> brightness;

    // Average these across frames once the lighting test finishes.
    double total_contrast = 0;
    double total_dark_percent = 0;

private:
    std::uint64_t last_sequence = 0;
    std::chrono::steady_clock::time_point last_arrival;
};

struct Summary {
    double mean;
    double p95;
    double maximum;
};

Summary summarize(std::vector<double> samples);

#pragma once

#include <opencv2/core/mat.hpp>

// Lighting measurements for a single frame, before any preview text is drawn.
struct ImageQuality {
    double brightness;    // Average grayscale value, from 0 to 255.
    double contrast;      // Standard deviation of the grayscale values.
    double dark_percent;  // Percentage of pixels below 16.
};

// Throws std::invalid_argument if the image is empty or isn't an 8-bit BGR frame.
ImageQuality analyze_image_quality(const cv::Mat& image);

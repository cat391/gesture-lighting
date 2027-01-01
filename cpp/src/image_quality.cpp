#include "image_quality.h"

#include <opencv2/imgproc.hpp>

#include <stdexcept>

// Measure the lighting in one image without changing the original camera frame.
ImageQuality analyze_image_quality(const cv::Mat& image) {
    // A missing frame shouldn't be mistaken for a dark room.
    if (image.empty() || image.dims != 2 || image.type() != CV_8UC3) {
        throw std::invalid_argument("Expected a nonempty 8-bit BGR image.");
    }

    cv::Mat grayscale;
    cv::cvtColor(image, grayscale, cv::COLOR_BGR2GRAY);

    // Two scenes can have the same average brightness but very different shadows.
    cv::Scalar mean_brightness;
    cv::Scalar contrast;
    cv::meanStdDev(grayscale, mean_brightness, contrast);

    constexpr int dark_threshold = 16;
    int dark_pixels = cv::countNonZero(grayscale < dark_threshold);
    double dark_percent = 100.0 * dark_pixels / grayscale.total();

    return {mean_brightness[0], contrast[0], dark_percent};
}

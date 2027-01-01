#include "image_quality.h"

#include <iostream>
#include <stdexcept>

using std::cerr;

// Build small images with known pixel values so these tests run without a camera.
int main() {
    cv::Mat black(2, 2, CV_8UC3, cv::Scalar::all(0));
    ImageQuality darkness = analyze_image_quality(black);

    if (darkness.brightness != 0 || darkness.contrast != 0 || darkness.dark_percent != 100) {
        cerr << "A black image should be completely dark with no contrast.\n";
        return 1;
    }

    // Only 15 falls below the cutoff. A value of 16 is right on the boundary.
    cv::Mat split(1, 2, CV_8UC3, cv::Scalar::all(15));
    split.col(1).setTo(cv::Scalar::all(16));
    ImageQuality boundary = analyze_image_quality(split);

    if (boundary.brightness != 15.5 || boundary.contrast != 0.5 || boundary.dark_percent != 50) {
        cerr << "Expected half the pixels to be below 16.\n";
        return 1;
    }

    // Pure red converts to 76. Treating the camera's BGR channels as RGB would give 29.
    cv::Mat red(2, 2, CV_8UC3, cv::Scalar(0, 0, 255));
    ImageQuality color = analyze_image_quality(red);

    if (color.brightness != 76 || color.contrast != 0 || color.dark_percent != 0) {
        cerr << "Check the order of the color channels.\n";
        return 1;
    }

    for (const auto& invalid : {cv::Mat{}, cv::Mat(1, 1, CV_8UC1), cv::Mat(1, 1, CV_16UC3)}) {
        try {
            analyze_image_quality(invalid);
            cerr << "An empty or incorrectly formatted image should be rejected.\n";
            return 1;
        } catch (const std::invalid_argument&) {
            // No lighting decision should be made from an invalid frame.
        }
    }

    return 0;
}

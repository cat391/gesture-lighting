#include "pose_input.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

using std::runtime_error;

// Floating-point arithmetic can introduce small rounding errors during rescaling.
static bool close_to(float actual, float expected) {
    return std::abs(actual - expected) < 0.0001f;
}

// A 720p camera frame should occupy 126 rows, with 49 rows of padding on each side.
static void check_detector() {
    const cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar(0, 64, 255));
    const auto input = prepare_detector_input(frame);
    const auto& tensor = input.tensor;

    if (tensor.type() != CV_32F || tensor.dims != 4 || tensor.size[0] != 1 ||
        tensor.size[1] != 3 || tensor.size[2] != 224 || tensor.size[3] != 224) {
        throw runtime_error("Unexpected detector input layout.");
    }

    // Each color has its own 224 x 224 plane.
    const auto red = tensor.ptr<float>(0, 0);
    const auto green = tensor.ptr<float>(0, 1);
    const auto blue = tensor.ptr<float>(0, 2);
    const int first_pixel = 49 * 224;
    if (red[first_pixel - 1] != 0 || !close_to(red[first_pixel], 1) ||
        !close_to(green[first_pixel], 128.0f / 255 - 1) ||
        !close_to(blue[first_pixel], -1) || red[175 * 224] != 0) {
        throw runtime_error("Check detector padding, color order and normalization.");
    }

    if (cv::norm(input.frame_point({112, 112}) - cv::Point2f(640, 360)) > 0.001) {
        throw runtime_error("The detector center should map to the camera center.");
    }

    // A portrait frame with an odd number of padding columns needs one extra on the right.
    const cv::Mat portrait(224, 101, CV_8UC3, cv::Scalar::all(255));
    const auto narrow = prepare_detector_input(portrait);
    const auto row = narrow.tensor.ptr<float>(0, 0, 0);
    if (row[60] != 0 || !close_to(row[61], 1) || !close_to(row[161], 1) ||
        row[162] != 0 || narrow.frame_point({61, 0}) != cv::Point2f(0, 0)) {
        throw runtime_error("Incorrect horizontal padding for a portrait frame.");
    }
}

// Use a colored pixel to check that cropping and mapping back agree after rotation.
static void check_landmarker() {
    cv::Mat frame(180, 180, CV_8UC3, cv::Scalar::all(0));
    frame.at<cv::Vec3b>(100, 112) = {0, 64, 255};

    // A person tilted 90 degrees has their head to the right of their hips.
    const cv::Point2f hips(80, 100);
    const auto input = prepare_landmark_input(frame, hips, {144, 100});
    const auto& tensor = input.tensor;
    if (tensor.type() != CV_32F || tensor.dims != 4 || tensor.size[0] != 1 ||
        tensor.size[1] != 256 || tensor.size[2] != 256 || tensor.size[3] != 3) {
        throw runtime_error("Unexpected landmark input layout.");
    }

    const auto pixel = tensor.ptr<float>(0, 64, 128);
    if (!close_to(pixel[0], 1) || !close_to(pixel[1], 64.0f / 255) || pixel[2] != 0 ||
        input.frame_point({128, 64}) != cv::Point2f(112, 100) ||
        input.frame_point({128, 128}) != hips) {
        throw runtime_error("The rotated crop should put the colored pixel above the hips.");
    }

    // Near a frame edge, pad the missing area instead of shifting the person off center.
    const cv::Mat white(100, 100, CV_8UC3, cv::Scalar::all(255));
    const auto edge = prepare_landmark_input(white, {10, 50}, {10, 10});
    if (edge.tensor.ptr<float>(0, 128, 0)[0] != 0 ||
        !close_to(edge.tensor.ptr<float>(0, 128, 128)[0], 1)) {
        throw runtime_error("Expected black padding outside the camera frame.");
    }
}

// Reject bad frames and crops before passing them to OpenCV.
static void check_invalid_inputs() {
    for (const auto& frame : {cv::Mat{}, cv::Mat(4, 4, CV_8UC1), cv::Mat(4, 4, CV_32FC3)}) {
        try {
            prepare_detector_input(frame);
            throw runtime_error("Accepted an invalid camera frame.");
        } catch (const std::invalid_argument&) {
            // Expected for empty frames and frames in the wrong format.
        }
    }

    try {
        const cv::Mat frame(20, 20, CV_8UC3);
        prepare_landmark_input(frame, {10, 10}, {10, 10});
        throw runtime_error("Accepted a crop with no width or height.");
    } catch (const std::invalid_argument&) {
        // The two points must be distinct to define a crop.
    }
}

int main() {
    try {
        check_detector();
        check_landmarker();
        check_invalid_inputs();
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
    return 0;
}

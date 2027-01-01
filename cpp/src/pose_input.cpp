#include "pose_input.h"

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

using std::invalid_argument;

// Both networks start with the same 8-bit BGR image from the camera.
static void check_frame(const cv::Mat& frame) {
    if (frame.empty() || frame.dims != 2 || frame.type() != CV_8UC3) {
        throw invalid_argument("Expected a nonempty 8-bit BGR camera frame.");
    }
}

// Convert a point in the pose model's input image back to pixel coordinates
// in the original camera frame, accounting for resizing, padding, or cropping.
cv::Point2f PoseInput::frame_point(cv::Point2f model_point) const {
    const cv::Vec3f point(model_point.x, model_point.y, 1);
    const cv::Vec2f result = model_to_frame * point;
    return {result[0], result[1]};
}

// Prepare a 224 x 224 image for the person detector and save the transform
// that maps detections back to the original camera frame.
PoseInput prepare_detector_input(const cv::Mat& frame) {
    check_frame(frame);

    // Scale both dimensions by the same factor so the longer side fits exactly.
    constexpr int side = 224;
    const int longest = std::max(frame.cols, frame.rows);
    const int width = std::max(1, frame.cols * side / longest);
    const int height = std::max(1, frame.rows * side / longest);
    // Split the leftover space between opposite edges to center the image.
    const int left = (side - width) / 2;
    const int top = (side - height) / 2;

    cv::Mat resized;
    cv::resize(frame, resized, {width, height});

    // Convert pixel values from [0, 255] to [-1, 1] before adding the border.
    // The detector expects zero padding. A black border added first would become -1.
    cv::Mat normalized;
    resized.convertTo(normalized, CV_32F, 2.0 / 255, -1);

    cv::Mat square;
    cv::copyMakeBorder(normalized, square, top, side - height - top,
                       left, side - width - left, cv::BORDER_CONSTANT);

    // OpenCV stores each pixel as blue, green, red. The detector expects
    // all the red values together, followed by green and then blue.
    const bool swap_red_blue = true;
    cv::Mat tensor = cv::dnn::blobFromImage(square, 1, {}, {}, swap_red_blue);

    // To undo the resize, use the actual width and height because the shorter
    // side may have rounded down. Subtract the padding before scaling each point.
    const float scale_x = static_cast<float>(frame.cols) / width;
    const float scale_y = static_cast<float>(frame.rows) / height;
    const cv::Matx23f model_to_frame(scale_x, 0, -left * scale_x,
                                    0, scale_y, -top * scale_y);
    return {tensor, model_to_frame};
}

// Center the hips and turn the person upright in a single resampling step.
PoseInput prepare_landmark_input(const cv::Mat& frame, cv::Point2f hip_center,
                                 cv::Point2f body_top) {
    check_frame(frame);

    constexpr int side = 256;
    constexpr float half_side = side / 2.0f;
    const cv::Point2f up = body_top - hip_center;
    const double radius = cv::norm(up);
    if (!std::isfinite(radius) || radius < 1) {
        throw invalid_argument("Expected a finite body radius of at least one pixel.");
    }

    // Image y increases downward. Rotate the up vector clockwise by 90 degrees
    // to find the right edge of the crop, even when the person leans.
    const cv::Point2f right(-up.y, up.x);
    const cv::Point2f top_left = body_top - right;
    const cv::Matx23f model_to_frame(right.x / half_side, -up.x / half_side, top_left.x,
                                    right.y / half_side, -up.y / half_side, top_left.y);

    // Look up each output pixel in the original frame. Areas outside it stay black.
    cv::Mat crop;
    cv::warpAffine(frame, crop, model_to_frame, {side, side},
                   cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);

    // The landmarker keeps RGB together per pixel and expects values from 0 to 1.
    cv::Mat rgb;
    cv::cvtColor(crop, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb, CV_32F, 1.0 / 255);
    return {rgb.reshape(1, {1, side, side, 3}), model_to_frame};
}

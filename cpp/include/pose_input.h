#pragma once

#include <opencv2/core.hpp>

// Keep the prepared pixels and their position in the camera frame together.
struct PoseInput {
    cv::Mat tensor;
    cv::Matx23f model_to_frame;

    // Convert a point in model pixels back to the original camera frame.
    cv::Point2f frame_point(cv::Point2f model_point) const;
};

// Fit the entire BGR camera frame into the square person detector input.
PoseInput prepare_detector_input(const cv::Mat& frame);

// The detector gives us the hip center and a point one body radius above it.
// Both points are in camera pixels.
PoseInput prepare_landmark_input(const cv::Mat& frame, cv::Point2f hip_center,
                                 cv::Point2f body_top);

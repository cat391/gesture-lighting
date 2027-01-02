#pragma once

#include "pose_input.h"
#include "pose_models.h"

#include <array>
#include <optional>
#include <vector>

// The detector supplies the two points we need to crop and rotate the frame.
struct PersonDetection {
    cv::Point2f hip_center;
    cv::Point2f body_top;
    float confidence;
};

struct PoseLandmark {
    cv::Point2f pixel;  // Position in the original camera frame.
    float visibility;   // How likely the joint is to be unobstructed.
    float presence;     // How likely the joint is to be in the image.
};

struct Pose {
    // MediaPipe labels left and right from the person's perspective.
    enum Joint {
        nose = 0,
        left_shoulder = 11, right_shoulder = 12,
        left_elbow = 13, right_elbow = 14,
        left_wrist = 15, right_wrist = 16,
        left_index = 19, right_index = 20,
        left_hip = 23, right_hip = 24,
        left_knee = 25, right_knee = 26,
        left_ankle = 27, right_ankle = 28
    };

    float confidence;
    std::array<PoseLandmark, 33> landmarks;
};

// Select one person's crop from the detector's grid of predictions.
std::optional<PersonDetection> decode_person(const PoseInput& input,
                                             const std::vector<cv::Mat>& outputs);

// Recover the body points and their individual scores from the cropped image.
std::optional<Pose> decode_pose(const PoseInput& input, const std::vector<cv::Mat>& outputs);

// Follow the strongest person detection. An empty result means no usable pose this frame.
std::optional<Pose> estimate_pose(PoseModels& models, const cv::Mat& frame);

// Left and right refer to camera views. Either camera can lose sight of the person.
struct PosePair {
    std::optional<Pose> left;
    std::optional<Pose> right;
};

// Use the two original images from one matched pair.
PosePair estimate_pose_pair(PoseModels& models, const cv::Mat& left, const cv::Mat& right);

#include "pose_overlay.h"

#include <iostream>

using std::cerr;

// Count any color change, including an outline or a partially blended edge.
static bool blank(const cv::Mat& image) {
    return cv::norm(image, cv::NORM_INF) == 0;
}

// Draw two horizontal arms so their positions and the gap between them are known.
int main() {
    cv::Mat frame = cv::Mat::zeros(200, 320, CV_8UC3);
    Pose pose{};
    draw_skeleton(frame, pose);
    if (!blank(frame)) {
        cerr << "A pose with no visible joints should leave the frame alone.\n";
        return 1;
    }

    pose.landmarks[Pose::left_shoulder] = {{40, 50}, 1, 1};
    pose.landmarks[Pose::left_elbow] = {{120, 50}, 1, 1};
    pose.landmarks[Pose::left_wrist] = {{200, 50}, 1, 1};
    pose.landmarks[Pose::right_elbow] = {{120, 150}, 1, 1};
    pose.landmarks[Pose::right_wrist] = {{200, 150}, 1, 1};
    draw_skeleton(frame, pose);

    const auto left = frame.at<cv::Vec3b>(50, 160);
    const auto right = frame.at<cv::Vec3b>(150, 160);
    if (left == right || left == cv::Vec3b{} || right == cv::Vec3b{} ||
        !blank(frame(cv::Rect(0, 80, 320, 40)))) {
        cerr << "Expected two separate arms in different colors.\n";
        return 1;
    }

    // Both endpoints are visible, but a hidden elbow must interrupt the arm.
    pose.landmarks[Pose::left_elbow].visibility = 0.49f;
    pose.landmarks[Pose::right_wrist].presence = 0.49f;
    frame.setTo(0);
    draw_skeleton(frame, pose);
    if (!blank(frame(cv::Rect(60, 30, 120, 40))) ||
        !blank(frame(cv::Rect(140, 130, 100, 40))) ||
        blank(frame(cv::Rect(190, 40, 20, 20)))) {
        cerr << "Only reliable joints and connections should remain.\n";
        return 1;
    }

    // Never connect a visible wrist to an offscreen point.
    pose.landmarks[Pose::left_index] = {{340, 50}, 1, 1};
    frame.setTo(0);
    draw_skeleton(frame, pose);
    if (!blank(frame(cv::Rect(220, 0, 100, 200)))) {
        cerr << "A point outside the frame should not produce a partial line.\n";
        return 1;
    }

    return 0;
}

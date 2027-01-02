#include "pose_overlay.h"

#include <opencv2/imgproc.hpp>

#include <initializer_list>
#include <optional>

namespace {

// A point can be inside the image but hidden behind another part of the body.
bool visible(const PoseLandmark& joint, cv::Size frame_size) {
    constexpr float minimum_score = 0.5f;
    return joint.presence >= minimum_score && joint.visibility >= minimum_score &&
           joint.pixel.x >= 0 && joint.pixel.x < frame_size.width &&
           joint.pixel.y >= 0 && joint.pixel.y < frame_size.height;
}

// Connect neighboring joints in order. A missing elbow must break the line
// so we never draw a shortcut straight from the shoulder to the wrist.
void draw_chain(cv::Mat& frame, const Pose& pose, std::initializer_list<Pose::Joint> joints,
                const cv::Scalar& color, int thickness) {
    const cv::Scalar outline(22, 19, 16);
    std::optional<cv::Point> previous;

    for (auto index : joints) {
        const auto& joint = pose.landmarks[index];
        if (!visible(joint, frame.size())) {
            previous.reset();
            continue;
        }

        const cv::Point point = joint.pixel;
        if (previous) {
            // A dark edge keeps the colored lines readable against bright walls.
            cv::line(frame, *previous, point, outline, thickness + 3, cv::LINE_AA);
            cv::line(frame, *previous, point, color, thickness, cv::LINE_AA);
        }
        previous = point;
    }

    // Put the joint markers on top so the lines don't cover them.
    for (auto index : joints) {
        const auto& joint = pose.landmarks[index];
        if (visible(joint, frame.size())) {
            cv::circle(frame, joint.pixel, thickness + 4, outline, cv::FILLED, cv::LINE_AA);
            cv::circle(frame, joint.pixel, thickness + 2, color, cv::FILLED, cv::LINE_AA);
        }
    }
}

}  // namespace

// Draw the arms last and slightly thicker so pointing stays easy to follow.
void draw_skeleton(cv::Mat& frame, const Pose& pose) {
    const cv::Scalar left(197, 237, 38);
    const cv::Scalar right(43, 148, 255);
    const cv::Scalar white(245, 245, 245);

    draw_chain(frame, pose, {Pose::nose}, white, 2);
    draw_chain(frame, pose, {Pose::left_shoulder, Pose::right_shoulder, Pose::right_hip,
                             Pose::left_hip, Pose::left_shoulder}, white, 2);
    draw_chain(frame, pose, {Pose::left_hip, Pose::left_knee, Pose::left_ankle}, left, 2);
    draw_chain(frame, pose, {Pose::right_hip, Pose::right_knee, Pose::right_ankle}, right, 2);

    draw_chain(frame, pose, {Pose::left_shoulder, Pose::left_elbow, Pose::left_wrist,
                             Pose::left_index}, left, 4);
    draw_chain(frame, pose, {Pose::right_shoulder, Pose::right_elbow, Pose::right_wrist,
                             Pose::right_index}, right, 4);
}

#include "pose.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>

using std::nullopt;
using std::optional;
using std::vector;

// Each detector row describes offsets from a fixed point called an anchor.
// Rows run left to right, then top to bottom, starting with the finest grid.
static vector<cv::Point2f> detector_anchors() {
    vector<cv::Point2f> anchors;
    // The three grids contribute 28 x 28 x 2, 14 x 14 x 2 and 7 x 7 x 6 rows.
    for (int step : {8, 16, 32}) {
        const int predictions_per_cell = step == 32 ? 6 : 2;

        for (int y = step / 2; y < 224; y += step) {
            for (int x = step / 2; x < 224; x += step) {
                anchors.insert(anchors.end(), predictions_per_cell, cv::Point2f(x, y));
            }
        }
    }
    return anchors;
}

// Check the layout before reading a row through a float pointer.
static bool matches(const cv::Mat& output, std::initializer_list<int> shape) {
    return output.type() == CV_32F &&
           std::equal(shape.begin(), shape.end(), output.size.p, output.size.p + output.dims);
}

// The detector and individual landmark scores are logits. A raw zero means 50%.
static float sigmoid(float score) {
    return 1.0 / (1.0 + std::exp(-static_cast<double>(score)));
}

// Pick the highest scoring person whose crop has a usable size.
optional<PersonDetection> decode_person(const PoseInput& input, const vector<cv::Mat>& outputs) {
    static const auto anchors = detector_anchors();
    const int count = static_cast<int>(anchors.size());
    if (outputs.size() < 2 || !matches(outputs[0], {1, count, 12}) ||
        !matches(outputs[1], {1, count, 1})) {
        throw std::invalid_argument("Unexpected person detector output layout.");
    }

    // Start at 50% confidence and compare raw scores to avoid converting every row.
    optional<PersonDetection> best;
    float best_score = 0;

    for (int row = 0; row < count; ++row) {
        const float score = outputs[1].ptr<float>(0, row)[0];
        if (!std::isfinite(score) || score < best_score) {
            continue;
        }

        // Skip the four box values. The next two pairs locate the hips and body top.
        const float* offsets = outputs[0].ptr<float>(0, row);
        const auto hips = input.frame_point(anchors[row] + cv::Point2f(offsets[4], offsets[5]));
        const auto top = input.frame_point(anchors[row] + cv::Point2f(offsets[6], offsets[7]));
        const double radius = cv::norm(top - hips);
        if (!std::isfinite(radius) || radius < 1) {
            continue;
        }

        best = PersonDetection{hips, top, sigmoid(score)};
        best_score = score;
    }
    return best;
}

// Map the 33 body landmarks back to camera pixels. The remaining six are internal
// points used by MediaPipe, so we leave them out of the returned pose.
optional<Pose> decode_pose(const PoseInput& input, const vector<cv::Mat>& outputs) {
    if (outputs.size() < 2 || !matches(outputs[0], {1, 195}) || !matches(outputs[1], {1, 1})) {
        throw std::invalid_argument("Unexpected pose landmarker output layout.");
    }

    // Unlike the detector score, the overall pose confidence is already a probability.
    const float confidence = outputs[1].at<float>(0, 0);
    if (!std::isfinite(confidence) || confidence < 0.5f || confidence > 1) {
        return nullopt;
    }

    Pose pose;
    pose.confidence = confidence;
    const float* values = outputs[0].ptr<float>(0);
    for (auto& landmark : pose.landmarks) {
        // Each group contains x, y, relative depth, visibility and presence.
        // Stereo reconstruction will give us depth in room coordinates later.
        landmark.pixel = input.frame_point({values[0], values[1]});
        if (!std::isfinite(landmark.pixel.x) || !std::isfinite(landmark.pixel.y) ||
            !std::isfinite(values[3]) || !std::isfinite(values[4])) {
            return nullopt;
        }

        landmark.visibility = sigmoid(values[3]);
        landmark.presence = sigmoid(values[4]);
        values += 5;
    }
    return pose;
}

// Run the second network only when the first one finds a person.
optional<Pose> estimate_pose(PoseModels& models, const cv::Mat& frame) {
    const auto detector = prepare_detector_input(frame);
    const auto detections = run_model(models.person_detector, detector.tensor);
    const auto person = decode_person(detector, detections);
    if (!person) {
        return nullopt;
    }

    const auto crop = prepare_landmark_input(frame, person->hip_center, person->body_top);
    const auto predictions = run_model(models.pose_landmarker, crop.tensor);
    return decode_pose(crop, predictions);
}

// Finish decoding one image before reusing the same networks for the other.
// Each result owns its coordinates, so a miss on one side leaves the other intact.
PosePair estimate_pose_pair(PoseModels& models, const cv::Mat& left, const cv::Mat& right) {
    PosePair poses;
    poses.left = estimate_pose(models, left);
    poses.right = estimate_pose(models, right);
    return poses;
}

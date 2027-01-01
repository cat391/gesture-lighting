#include "pose.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using std::runtime_error;
using std::vector;

// Start with all scores below the cutoff, then change only the rows under test.
static void check_detector() {
    const cv::Mat frame(224, 224, CV_8UC3, cv::Scalar::all(0));
    const auto input = prepare_detector_input(frame);
    cv::Mat offsets(vector<int>{1, 2254, 12}, CV_32F, cv::Scalar(0));
    cv::Mat scores(vector<int>{1, 2254, 1}, CV_32F, cv::Scalar(-1));
    const vector<cv::Mat> outputs{offsets, scores};

    // The first row on each grid has a different anchor. Move its hips by (2, 3).
    struct Example {
        int row;
        int center;
    };
    for (const auto example : {Example{0, 4}, Example{1568, 8}, Example{1960, 16},
                               Example{2253, 208}}) {
        float* row = offsets.ptr<float>(0, example.row);
        row[4] = 2;
        row[5] = 3;
        row[6] = 2;
        row[7] = -7;
        if (decode_person(input, outputs)) {
            throw runtime_error("A low score should reject an otherwise valid crop.");
        }

        scores.ptr<float>(0, example.row)[0] = 0;
        const auto person = decode_person(input, outputs);
        const cv::Point2f center(example.center, example.center);
        if (!person || person->confidence != 0.5f ||
            person->hip_center != center + cv::Point2f(2, 3) ||
            person->body_top != center + cv::Point2f(2, -7)) {
            throw runtime_error("Incorrect anchor, point offset or detector confidence.");
        }
        scores.ptr<float>(0, example.row)[0] = -1;
    }

    // The highest score is unusable because both points in row 1 coincide.
    scores.ptr<float>(0, 0)[0] = 2;
    scores.ptr<float>(0, 1)[0] = 3;
    scores.ptr<float>(0, 1568)[0] = 1;
    const auto best = decode_person(input, outputs);
    if (!best || best->hip_center != cv::Point2f(6, 7)) {
        throw runtime_error("Expected the strongest valid detection.");
    }

    try {
        decode_person(input, {scores, offsets});
        throw runtime_error("Swapped detector outputs should be rejected.");
    } catch (const std::invalid_argument&) {
        // A layout error should be reported separately from an empty frame.
    }
}

// Place a wrist above the hips in a rotated crop and check its camera coordinates.
static void check_landmarks() {
    const cv::Mat frame(180, 180, CV_8UC3, cv::Scalar::all(0));
    const auto input = prepare_landmark_input(frame, {80, 100}, {144, 100});
    cv::Mat values = cv::Mat::zeros(1, 195, CV_32F);
    cv::Mat confidence(1, 1, CV_32F, cv::Scalar(0.49));
    const vector<cv::Mat> outputs{values, confidence};

    // Five values per landmark. A visibility logit of log(3) gives 75% visibility.
    float* wrist = values.ptr<float>() + 5 * 15;
    wrist[0] = 128;
    wrist[1] = 64;
    wrist[2] = -12;
    wrist[3] = std::log(3.0f);
    wrist[4] = 0;

    if (decode_pose(input, outputs)) {
        throw runtime_error("A low overall confidence should reject the pose.");
    }

    confidence.at<float>(0, 0) = 0.8f;
    const auto pose = decode_pose(input, outputs);
    if (!pose || pose->confidence != 0.8f || pose->landmarks.size() != 33) {
        throw runtime_error("Expected 33 landmarks and the original pose confidence.");
    }

    const auto& left_wrist = pose->landmarks[Pose::left_wrist];
    if (left_wrist.pixel != cv::Point2f(112, 100) ||
        std::abs(left_wrist.visibility - 0.75f) > 0.0001f || left_wrist.presence != 0.5f) {
        throw runtime_error("Incorrect wrist position, visibility or presence.");
    }

    wrist[0] = std::numeric_limits<float>::quiet_NaN();
    if (decode_pose(input, outputs)) {
        throw runtime_error("Invalid coordinates should reject the pose.");
    }
}

int main() {
    try {
        check_detector();
        check_landmarks();
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << '\n';
        return 1;
    }
    return 0;
}

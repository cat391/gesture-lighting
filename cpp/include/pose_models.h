#pragma once

#include <opencv2/dnn.hpp>

#include <filesystem>
#include <vector>

// Load both networks once so we can reuse them across camera frames.
struct PoseModels {
    explicit PoseModels(const std::filesystem::path& directory);

    cv::dnn::Net person_detector;
    cv::dnn::Net pose_landmarker;
};

// Run one network on an input that already has the layout it expects.
std::vector<cv::Mat> run_model(cv::dnn::Net& model, const cv::Mat& input);

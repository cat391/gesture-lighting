#include "pose_models.h"

#include <stdexcept>

using std::filesystem::path;
using std::vector;

// Give a missing file a clearer error than the ONNX reader would.
static cv::dnn::Net load_model(const path& file) {
    if (!std::filesystem::is_regular_file(file)) {
        throw std::runtime_error("Missing model file: " + file.string());
    }

    return cv::dnn::readNetFromONNX(file.string());
}

// The detector finds the person. The landmarker works on a crop of that person.
PoseModels::PoseModels(const path& directory)
    : person_detector(load_model(directory / "person_detection_mediapipe_2023mar.onnx")),
      pose_landmarker(load_model(directory / "pose_estimation_mediapipe_2023mar.onnx")) {}

// Each network returns several arrays, including separate predictions and scores.
vector<cv::Mat> run_model(cv::dnn::Net& model, const cv::Mat& input) {
    model.setInput(input);

    vector<cv::Mat> outputs;
    model.forward(outputs, model.getUnconnectedOutLayersNames());
    return outputs;
}

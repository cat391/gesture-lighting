#include "pose.h"
#include "pose_input.h"
#include "pose_models.h"

#include <iostream>
#include <stdexcept>
#include <string>

using std::cerr;
using std::cout;
using std::runtime_error;
using std::string;
using std::vector;
using Shape = vector<int>;

// Check that the network accepts the prepared image and returns usable arrays.
static void check_model(const string& name, cv::dnn::Net& model,
                        const cv::Mat& input, const vector<Shape>& expected_shapes) {
    const auto outputs = run_model(model, input);

    if (outputs.size() != expected_shapes.size()) {
        throw runtime_error(name + " returned an unexpected number of outputs.");
    }

    for (std::size_t i = 0; i < outputs.size(); ++i) {
        const auto& output = outputs[i];
        // OpenCV stores one integer per dimension, much like a C array.
        const Shape shape(output.size.p, output.size.p + output.dims);

        if (shape != expected_shapes[i] || output.type() != CV_32F ||
            !cv::checkRange(output)) {
            throw runtime_error(name + " returned invalid output " + std::to_string(i));
        }
    }

    cout << name << " passed with " << outputs.size() << " outputs.\n";
}

int main(int argc, char* argv[]) {
    if (argc != 2) {
        cerr << "Usage: pose_check <model-directory>\n";
        return 1;
    }

    try {
        const std::filesystem::path directory = argv[1];
        if (!std::filesystem::exists(directory)) {
            cerr << "Fetch the models with cmake --build build --target fetch_pose_models\n";
            return 77;  // CTest skips this check until the models are downloaded.
        }

        PoseModels models(directory);

        const cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar(20, 60, 100));
        const auto detector = prepare_detector_input(frame);
        check_model("Person detector", models.person_detector, detector.tensor,
                    {{1, 2254, 12}, {1, 2254, 1}});

        // There is no person in this test image, so supply the two crop points ourselves.
        const auto landmarks = prepare_landmark_input(frame, {640, 360}, {640, 60});
        check_model("Pose landmarker", models.pose_landmarker, landmarks.tensor,
                    {{1, 195}, {1, 1}, {1, 256, 256, 1}, {1, 64, 64, 39}, {1, 117}});

        const cv::Mat dark_frame = cv::Mat::zeros(360, 640, CV_8UC3);
        const auto poses = estimate_pose_pair(models, frame, dark_frame);
        if (poses.left || poses.right) {
            throw runtime_error("Solid colors should not produce a pose in either view.");
        }
    } catch (const std::exception& failure) {
        cerr << failure.what() << '\n';
        return 1;
    }

    return 0;
}

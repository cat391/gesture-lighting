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

// A blank input exercises the network without needing a camera or a person.
static void check_model(const string& name, cv::dnn::Net& model,
                        const Shape& input_shape, const vector<Shape>& expected_shapes) {
    const cv::Mat input(input_shape, CV_32F, cv::Scalar(0));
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

        // The detector stores RGB in separate planes. The landmarker groups RGB per pixel.
        check_model("Person detector", models.person_detector, {1, 3, 224, 224},
                    {{1, 2254, 12}, {1, 2254, 1}});
        check_model("Pose landmarker", models.pose_landmarker, {1, 256, 256, 3},
                    {{1, 195}, {1, 1}, {1, 256, 256, 1}, {1, 64, 64, 39}, {1, 117}});
    } catch (const std::exception& failure) {
        cerr << failure.what() << '\n';
        return 1;
    }

    return 0;
}

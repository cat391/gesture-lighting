#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio/registry.hpp>

#include <iostream>

using std::cerr;
using std::cout;

int main() {
    cout << "OpenCV " << cv::getVersionString() << '\n';

    // A synthetic frame lets us check image processing without opening a camera.
    // OpenCV stores color channels in blue, green, red order by default.
    const cv::Scalar red(0, 0, 255);
    const cv::Mat frame(720, 1280, CV_8UC3, red);

    cv::Mat grayscale;
    cv::cvtColor(frame, grayscale, cv::COLOR_BGR2GRAY);

    // Pure red becomes 76 on the 0-255 grayscale. Reversing red and blue gives 29.
    if (grayscale.size() != frame.size() || grayscale.type() != CV_8UC1 ||
        cv::mean(grayscale)[0] != 76) {
        cerr << "Unexpected result converting the test frame to grayscale.\n";
        return 1;
    }
    cout << "Converted " << frame.cols << " x " << frame.rows << " frame to grayscale.\n";

    const auto backends = cv::videoio_registry::getCameraBackends();
    if (backends.empty()) {
        cerr << "OpenCV has no registered camera backends.\n";
        return 1;
    }

    cout << "Registered camera backends:\n";
    for (auto backend : backends) {
        cout << "  " << cv::videoio_registry::getBackendName(backend) << '\n';
    }
    return 0;
}

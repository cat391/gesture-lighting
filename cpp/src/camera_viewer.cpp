#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <charconv>
#include <chrono>
#include <iostream>
#include <string>
#include <string_view>

using std::cerr;
using std::cout;
using std::string;
using std::to_string;
using Clock = std::chrono::steady_clock;

namespace {
constexpr int width = 1280;
constexpr int height = 720;
const string window_name = "Gesture Lighting";

// Draw the video source, resolution, and frame rate across the top of the frame.
void draw_status(cv::Mat& frame, const string& source, const string& fps) {
    string resolution = to_string(frame.cols) + " x " + to_string(frame.rows);
    string status = source + "   |   " + resolution + "   |   " + fps;
    cv::rectangle(frame, {0, 0, frame.cols, 42}, cv::Scalar::all(0), cv::FILLED);
    cv::putText(frame, status, {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar::all(255), 1, cv::LINE_AA);
}

// Check whether the preview window is hidden or has already been destroyed.
bool window_closed() {
    try {
        return cv::getWindowProperty(window_name, cv::WND_PROP_VISIBLE) == 0;
    } catch (const cv::Exception& error) {
        // Qt can destroy the last window before OpenCV checks its visibility.
        if (error.code == cv::Error::StsNullPtr) {
            return true;
        }
        throw;
    }
}

// Use this preview during development to check the camera feed and measure frame rate.
// The 90-frame demo lets you test the viewer without a camera.
int preview(cv::VideoCapture& camera, const string& source, bool demo) {
    using namespace std::chrono_literals;
    cv::Mat frame;
    auto sample_start = Clock::now();
    int frame_count = 0;
    string fps = "Measuring FPS";

    for (int frame_number = 0; !demo || frame_number < 90; ++frame_number) {
        if (demo) {
            frame.create(height, width, CV_8UC3);
            frame.setTo(cv::Scalar(50, 35, 25));
            cv::circle(frame, {50 + frame_number * 13, height / 2}, 30, {80, 220, 255}, cv::FILLED);
        } else if (!camera.read(frame) || frame.empty()) {
            cerr << "Lost the video feed from " << source << ".\n";
            return 1;
        }

        if (frame_number == 0) {
            cout << source << " at " << frame.cols << " x " << frame.rows << '\n';
            sample_start = Clock::now();
        } else {
            // Measure the preview loop, including the time spent drawing each frame.
            ++frame_count;
            auto now = Clock::now();
            std::chrono::duration<double> elapsed = now - sample_start;
            if (elapsed >= 1s) {
                fps = cv::format("%.1f FPS", frame_count / elapsed.count());
                cout << source << ": " << fps << '\n';
                frame_count = 0;
                sample_start = now;
            }
        }

        draw_status(frame, source, fps);
        cv::imshow(window_name, frame);
        int key = cv::waitKey(demo ? 33 : 1);
        if (key == 'q' || key == 'Q' || key == 27 || window_closed()) {
            break;
        }
    }
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const string usage = "Usage: camera_viewer <camera index> or camera_viewer --demo\n";
    if (argc != 2) {
        cerr << usage;
        return 1;
    }

    std::string_view argument = argv[1];
    cv::VideoCapture camera;
    try {
        if (argument == "--demo") {
            return preview(camera, "Demo", true);
        }

        int index = 0;
        const char* end = argument.data() + argument.size();
        auto parsed = std::from_chars(argument.data(), end, index);
        if (parsed.ec != std::errc{} || parsed.ptr != end || argument.front() == '-') {
            cerr << usage;
            return 1;
        }

        if (!camera.open(index)) {
            cerr << "Cannot open camera " << index << ". Check the index and camera permissions.\n";
            return 1;
        }

        // Request 720p, then use the actual frame dimensions for the overlay.
        camera.set(cv::CAP_PROP_FRAME_WIDTH, width);
        camera.set(cv::CAP_PROP_FRAME_HEIGHT, height);
        string source = "Camera " + to_string(index) + " / " + camera.getBackendName();
        return preview(camera, source, false);
    } catch (const cv::Exception& error) {
        cerr << "Camera viewer error: " << error.what() << '\n';
        return 1;
    }
}

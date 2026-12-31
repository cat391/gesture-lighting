#include "frame_pair.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

using std::cerr;
using std::cout;
using std::optional;
using std::string;
using std::to_string;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int requested_width = 1280;
constexpr int requested_height = 720;
const string window_name = "Gesture Lighting";
std::atomic<bool> interrupted{false};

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

// Give OpenCV time to process window events, even while we wait for a frame.
bool should_exit(int delay_ms) {
    int key = cv::waitKey(delay_ms);
    return interrupted || key == 'q' || key == 'Q' || key == 27 || window_closed();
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
            frame.create(requested_height, requested_width, CV_8UC3);
            frame.setTo(cv::Scalar(50, 35, 25));
            cv::Point center{50 + frame_number * 13, requested_height / 2};
            cv::circle(frame, center, 30, {80, 220, 255}, cv::FILLED);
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

        if (should_exit(demo ? 33 : 1)) {
            break;
        }
    }

    return 0;
}

// Use the original image size in the label, even when we shrink the preview.
string camera_label(const CameraFrame& frame, int index) {
    string label = cv::format("Camera %d   %d x %d", index, frame.image.cols, frame.image.rows);
    label += frame.fps > 0 ? cv::format("   %.1f FPS", frame.fps) : "   Measuring FPS";
    return label;
}

// Resize a separate image so the original frame stays available at full resolution.
cv::Mat preview_panel(const CameraFrame& frame, int index) {
    cv::Mat panel;
    cv::resize(frame.image, panel, {640, 360}, 0, 0, cv::INTER_AREA);

    // Draw a dark outline first so the white text stays readable against bright walls.
    string label = camera_label(frame, index);
    cv::putText(panel, label, {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar::all(0), 4, cv::LINE_AA);
    cv::putText(panel, label, {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar::all(255), 1, cv::LINE_AA);

    return panel;
}

// Show both images together with the time between their arrivals.
void show_pair(const FramePair& pair, int left_index, int right_index, double gap_ms) {
    cv::Mat left_panel = preview_panel(pair.left, left_index);
    cv::Mat right_panel = preview_panel(pair.right, right_index);

    cv::Mat combined;
    cv::hconcat(left_panel, right_panel, combined);

    string timing = cv::format("Arrival gap: %.1f ms", gap_ms);
    cv::rectangle(combined, {0, 326, 290, 34}, cv::Scalar::all(0), cv::FILLED);
    cv::putText(combined, timing, {12, 350}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar::all(255), 1, cv::LINE_AA);

    cv::imshow(window_name, combined);
}

// Each camera reads on its own thread. The main thread matches frames and updates the window.
int preview_pair(int left_index, int right_index) {
    using namespace std::chrono_literals;

    CameraStream left_camera(left_index);
    CameraStream right_camera(right_index);
    optional<CameraFrame> left_frame;
    optional<CameraFrame> right_frame;

    auto last_pair_time = Clock::now();
    auto sample_start = last_pair_time;
    int pair_count = 0;
    double total_gap_ms = 0;

    cv::namedWindow(window_name);

    while (true) {
        // If the previous match kept a frame, only ask the other camera for a new one.
        if (!left_frame) {
            left_frame = left_camera.take_latest();
        }

        if (!right_frame) {
            right_frame = right_camera.take_latest();
        }

        auto pair = match_frames(left_frame, right_frame);
        auto now = Clock::now();

        if (pair) {
            last_pair_time = now;

            // For the preview we only care how far apart the frames arrived.
            auto arrival_gap = pair->left.received_at - pair->right.received_at;
            std::chrono::duration<double, std::milli> gap_ms = std::chrono::abs(arrival_gap);
            show_pair(*pair, left_index, right_index, gap_ms.count());

            // A camera can deliver more frames than we can match with its partner.
            ++pair_count;
            total_gap_ms += gap_ms.count();
            std::chrono::duration<double> elapsed = now - sample_start;

            if (elapsed >= 1s) {
                double pairs_per_second = pair_count / elapsed.count();
                double mean_gap_ms = total_gap_ms / pair_count;

                cout << camera_label(pair->left, left_index)
                     << " | " << camera_label(pair->right, right_index)
                     << cv::format(" | %.1f pairs/s | mean gap %.1f ms", pairs_per_second, mean_gap_ms)
                     << std::endl;

                sample_start = now;
                pair_count = 0;
                total_gap_ms = 0;
            }
        } else if (now - last_pair_time > 5s) {
            cerr << "No matching frames for five seconds. Check both cameras.\n";
            return 1;
        }

        if (should_exit(2)) {
            return 0;
        }
    }
}

// Require the whole argument to be a camera number so a typo like "1x" can't open camera 1.
int camera_index(std::string_view argument) {
    int index = 0;
    const char* end = argument.data() + argument.size();
    auto parsed = std::from_chars(argument.data(), end, index);

    if (parsed.ec != std::errc{} || parsed.ptr != end || argument.front() == '-') {
        throw std::invalid_argument("Use a nonnegative camera index.");
    }

    return index;
}

}  // namespace

int main(int argc, char** argv) {
    const string usage = "Usage: camera_viewer <index> [second index] or camera_viewer --demo\n";

    if (argc != 2 && argc != 3) {
        cerr << usage;
        return 1;
    }

    // Let the capture threads finish their current reads when Ctrl+C is pressed.
    std::signal(SIGINT, [](int) { interrupted = true; });

    std::string_view argument = argv[1];
    cv::VideoCapture camera;

    try {
        if (argc == 2 && argument == "--demo") {
            return preview(camera, "Demo", true);
        }

        int index = camera_index(argument);

        if (argc == 3) {
            int second_index = camera_index(argv[2]);

            if (index == second_index) {
                cerr << "Choose two different cameras.\n";
                return 1;
            }

            return preview_pair(index, second_index);
        }

        if (!camera.open(index)) {
            cerr << "Cannot open camera " << index << ". Check the index and camera permissions.\n";
            return 1;
        }

        // Request 720p, then use the actual frame dimensions for the overlay.
        camera.set(cv::CAP_PROP_FRAME_WIDTH, requested_width);
        camera.set(cv::CAP_PROP_FRAME_HEIGHT, requested_height);

        string source = "Camera " + to_string(index) + " / " + camera.getBackendName();
        return preview(camera, source, false);
    } catch (const std::exception& error) {
        cerr << "Camera viewer error: " << error.what() << '\n';
        return 1;
    }
}

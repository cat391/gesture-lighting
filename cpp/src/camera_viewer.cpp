#include "frame_pair.h"
#include "gain_session.h"

#ifdef HAVE_POSE
#include "pose_overlay.h"
#endif

#ifdef __APPLE__
#include "mac_camera_gain.h"
#endif

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <iostream>
#include <memory>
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

#ifdef HAVE_POSE
// Use the same confidence label in the single and paired previews.
string pose_label(const optional<Pose>& pose) {
    return pose ? cv::format("Pose %.0f%%", pose->confidence * 100) : "No pose detected";
}

// Inference can take longer than a camera frame. Use the newest frame each time
// so the skeleton follows the person instead of falling further behind.
int preview_pose(int index, const string& model_directory) {
    using namespace std::chrono_literals;

    PoseModels models(model_directory);
    CameraStream camera(index);
    const string source = "Camera " + to_string(index);
    cv::namedWindow(window_name);

    auto last_frame = Clock::now();
    auto sample_start = last_frame;
    int frame_count = 0;
    int pose_count = 0;
    string fps = "Measuring FPS";

    while (!interrupted) {
        auto frame = camera.take_latest();
        if (!frame) {
            if (Clock::now() - last_frame > 5s) {
                cerr << "No frames from " << source << " for five seconds.\n";
                return 1;
            }
            if (should_exit(2)) {
                break;
            }
            continue;
        }

        // Keep predictions tied to this image. A missed detection clears the skeleton.
        const auto pose = estimate_pose(models, frame->image);
        if (pose) {
            draw_skeleton(frame->image, *pose);
            ++pose_count;
        }

        // Count processed frames, including those where no person was found.
        ++frame_count;
        last_frame = Clock::now();
        std::chrono::duration<double> elapsed = last_frame - sample_start;
        if (elapsed >= 1s) {
            fps = cv::format("%.1f FPS", frame_count / elapsed.count());
            cout << source << " | " << fps << " | Pose in " << pose_count
                 << " of " << frame_count << " frames" << std::endl;
            sample_start = last_frame;
            frame_count = 0;
            pose_count = 0;
        }

        draw_status(frame->image, source, fps + "   |   " + pose_label(pose));
        cv::imshow(window_name, frame->image);
        if (should_exit(1)) {
            break;
        }
    }

    return 0;
}
#endif

// Use the original image size in the label, even when we shrink the preview.
string camera_label(const CameraFrame& frame, int index) {
    string label = cv::format("Camera %d  %dx%d", index, frame.image.cols, frame.image.rows);
    label += frame.fps > 0 ? cv::format("  %.1f FPS", frame.fps) : "  -- FPS";
    return label;
}

// Resize a separate image so the original frame stays available at full resolution.
cv::Mat preview_panel(const CameraFrame& frame, int index, const string& pose_status) {
    cv::Mat panel;
    cv::resize(frame.image, panel, {640, 360}, 0, 0, cv::INTER_AREA);

    // Draw a dark outline first so the white text stays readable against bright walls.
    string label = camera_label(frame, index);
    if (!pose_status.empty()) {
        label += "  |  " + pose_status;
    }

    cv::putText(panel, label, {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.60,
                cv::Scalar::all(0), 4, cv::LINE_AA);
    cv::putText(panel, label, {12, 28}, cv::FONT_HERSHEY_SIMPLEX, 0.60,
                cv::Scalar::all(255), 1, cv::LINE_AA);

    return panel;
}

// Sample the full frame before drawing labels. Each camera adjusts independently.
class PreviewGain {
public:
    explicit PreviewGain(GainDevice& device) : session(device) {}

    // Leave time for the previous USB request to affect the image.
    void measure(const CameraFrame& frame, int index) {
        using namespace std::chrono_literals;

        if (frame.received_at < next_sample) {
            return;
        }

        ImageQuality quality = analyze_image_quality(frame.image);
        auto request = session.update(quality, frame.received_at);
        next_sample = frame.received_at + 250ms;

        label = cv::format("Gain %d   Brightness %.1f", session.reported_gain(), quality.brightness);
        if (request) {
            cout << "Camera " << index << "   " << label << "   Requesting " << *request << std::endl;
        }
    }

    GainSession session;
    string label = "Measuring light...";

private:
    Clock::time_point next_sample{};
};

// Draw on the resized panel so the labels stay out of the original frame.
void draw_gain(cv::Mat& panel, const string& label) {
    cv::rectangle(panel, {0, 288, 375, 34}, cv::Scalar::all(0), cv::FILLED);
    cv::putText(panel, label, {12, 312}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar::all(255), 1, cv::LINE_AA);
}

// Keep each camera's label separate from the number of pairs processed per second.
struct PairStatus {
    string left_pose;
    string right_pose;
    string rate;
    int left_count = 0;
    int right_count = 0;
    int both_count = 0;
};

#ifdef HAVE_POSE
// Update both labels on every pair. A missed detection on one side shouldn't
// clear the other skeleton or leave an old confidence score on screen.
void overlay_poses(FramePair& pair, const PosePair& poses, PairStatus& status) {
    status.left_pose = pose_label(poses.left);
    status.right_pose = pose_label(poses.right);

    if (poses.left) {
        draw_skeleton(pair.left.image, *poses.left);
        ++status.left_count;
    }
    if (poses.right) {
        draw_skeleton(pair.right.image, *poses.right);
        ++status.right_count;
    }
    if (poses.left && poses.right) {
        ++status.both_count;
    }
}
#endif

// Combine both previews with their capture timing and the processed pair rate.
cv::Mat pair_preview(const FramePair& pair, int left_index, int right_index, double gap_ms,
                     const optional<PreviewGain>& left_gain, const optional<PreviewGain>& right_gain,
                     const PairStatus& status) {
    cv::Mat left_panel = preview_panel(pair.left, left_index, status.left_pose);
    cv::Mat right_panel = preview_panel(pair.right, right_index, status.right_pose);

    if (left_gain && right_gain) {
        draw_gain(left_panel, left_gain->label);
        draw_gain(right_panel, right_gain->label);
    }

    cv::Mat combined;
    cv::hconcat(left_panel, right_panel, combined);

    string timing = cv::format("Arrival gap: %.1f ms", gap_ms);
    if (!status.rate.empty()) {
        timing += "   |   " + status.rate;
    }
    const int width = status.rate.empty() ? 290 : 540;
    cv::rectangle(combined, {0, 326, width, 34}, cv::Scalar::all(0), cv::FILLED);
    cv::putText(combined, timing, {12, 350}, cv::FONT_HERSHEY_SIMPLEX, 0.65,
                cv::Scalar::all(255), 1, cv::LINE_AA);

    return combined;
}

// Each camera reads on its own thread. The main thread matches frames and updates the window.
int preview_pair(int left_index, int right_index, bool adaptive,
                 const optional<string>& model_directory) {
    using namespace std::chrono_literals;

    // Check the model files before opening either camera or changing its gain.
    PairStatus status;
#ifdef HAVE_POSE
    optional<PoseModels> models;
    if (model_directory) {
        models.emplace(*model_directory);
        status.rate = "Measuring pairs/s";
    }
#else
    if (model_directory) {
        throw std::runtime_error("Pose preview requires OpenCV DNN.");
    }
#endif

    // Validate both camera identities before changing either one.
    std::unique_ptr<GainDevice> left_device, right_device;
    int backend = cv::CAP_ANY;
    if (adaptive) {
#ifdef __APPLE__
        left_device = open_mac_camera_gain(left_index);
        right_device = open_mac_camera_gain(right_index);
        backend = cv::CAP_AVFOUNDATION;
#else
        throw std::runtime_error("Adaptive gain currently requires macOS and two C270s.");
#endif
    }

    CameraStream left_camera(left_index, backend);
    CameraStream right_camera(right_index, backend);

    // Sessions go out of scope before the streams and their USB interfaces.
    optional<PreviewGain> left_gain, right_gain;
    if (adaptive) {
        left_gain.emplace(*left_device);
        right_gain.emplace(*right_device);
    }

    optional<CameraFrame> left_frame;
    optional<CameraFrame> right_frame;

    // Wait for both streams to settle before adjusting gain.
    auto last_pair_time = Clock::now();
    auto warmup_end = last_pair_time + 2s;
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
            if (adaptive && now >= warmup_end) {
                left_gain->measure(pair->left, left_index);
                right_gain->measure(pair->right, right_index);
            }

#ifdef HAVE_POSE
            if (models) {
                // Use the matched, full-resolution images before any labels are drawn.
                const auto poses = estimate_pose_pair(*models, pair->left.image, pair->right.image);
                overlay_poses(*pair, poses, status);
            }
#endif
            const auto preview = pair_preview(*pair, left_index, right_index, gap_ms.count(),
                                              left_gain, right_gain, status);
            cv::imshow(window_name, preview);

            // A camera can deliver more frames than we can match with its partner.
            ++pair_count;
            total_gap_ms += gap_ms.count();
            now = Clock::now();
            std::chrono::duration<double> elapsed = now - sample_start;

            if (elapsed >= 1s) {
                double pairs_per_second = pair_count / elapsed.count();
                double mean_gap_ms = total_gap_ms / pair_count;

                cout << camera_label(pair->left, left_index)
                     << " | " << camera_label(pair->right, right_index)
                     << cv::format(" | %.1f pairs/s | mean gap %.1f ms", pairs_per_second, mean_gap_ms)
                     << std::endl;

                if (model_directory) {
                    cout << "Pose detections in " << pair_count << " pairs"
                         << " | Left " << status.left_count << " | Right " << status.right_count
                         << " | Both " << status.both_count << std::endl;

                    status = {};
                    status.rate = cv::format("%.1f pairs/s", pairs_per_second);
                }

                if (adaptive && now >= warmup_end) {
                    cout << "Left: " << left_gain->label << " | Right: " << right_gain->label
                         << std::endl;
                }

                sample_start = now;
                pair_count = 0;
                total_gap_ms = 0;
            }
        } else if (now - last_pair_time > 5s) {
            cerr << "No matching frames for five seconds. Check both cameras.\n";
            return 1;
        }

        if (should_exit(2)) {
            break;
        }
    }

    if (adaptive) {
        bool left_restored = left_gain->session.close();
        bool right_restored = right_gain->session.close();
        if (!left_restored || !right_restored) {
            return 1;
        }
        cout << "Restored both cameras." << std::endl;
    }
    return 0;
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
    const string usage = "Usage: camera_viewer <index> [--pose <model-directory>]\n"
                         "       camera_viewer <index> <second index> [--pose <model-directory>] [--adaptive]\n"
                         "       camera_viewer --demo\n";

    if (argc < 2 || argc > 6) {
        cerr << usage;
        return 1;
    }

    // Let the capture threads finish their current reads when Ctrl+C is pressed.
    std::signal(SIGINT, [](int) { interrupted = true; });
    std::signal(SIGTERM, [](int) { interrupted = true; });

    std::string_view argument = argv[1];
    cv::VideoCapture camera;

    try {
        if (argc == 2 && argument == "--demo") {
            return preview(camera, "Demo", true);
        }

        int index = camera_index(argument);

        if (argc >= 3 && std::string_view(argv[2]) == "--pose") {
            if (argc != 4 || std::string_view(argv[3]) == "--adaptive") {
                cerr << usage;
                return 1;
            }
#ifdef HAVE_POSE
            return preview_pose(index, argv[3]);
#else
            throw std::runtime_error("Pose preview requires OpenCV DNN.");
#endif
        }

        if (argc >= 3) {
            int second_index = camera_index(argv[2]);

            if (index == second_index) {
                cerr << "Choose two different cameras.\n";
                return 1;
            }

            // Adaptive gain is optional with or without pose detection.
            const bool adaptive = std::string_view(argv[argc - 1]) == "--adaptive";
            const int end = adaptive ? argc - 1 : argc;
            optional<string> model_directory;
            if (end == 5 && std::string_view(argv[3]) == "--pose") {
                model_directory = argv[4];
            } else if (end != 3) {
                cerr << usage;
                return 1;
            }

            return preview_pair(index, second_index, adaptive, model_directory);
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

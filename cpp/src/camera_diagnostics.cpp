#include "camera_stats.h"
#include "frame_pair.h"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <thread>

using std::cout;
using std::optional;
using std::string_view;
using Clock = std::chrono::steady_clock;

namespace {

// Reject partial numbers before opening a camera.
int parse_number(string_view text) {
    int value = 0;
    const char* end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);

    if (result.ec != std::errc{} || result.ptr != end || text.front() == '-') {
        throw std::invalid_argument("Expected a nonnegative whole number.");
    }

    return value;
}

// A frame waiting for its partner has already been counted.
void read_next(CameraStream& camera, optional<CameraFrame>& pending, CameraStats& stats,
               Clock::time_point start) {
    if (pending) {
        return;
    }

    pending = camera.take_latest();
    if (pending && pending->received_at < start) {
        pending.reset();
    }

    if (pending) {
        stats.record(*pending);
    }
}

// Report how many frames reached the worker and what happened after that.
void print_camera(int index, const CameraStats& stats, double seconds,
                  std::size_t pair_count, bool pending) {
    auto captured = stats.frames_read + stats.frames_skipped;
    auto rejected = stats.frames_read - pair_count - (pending ? 1 : 0);

    cout << "Camera " << index << "  " << stats.resolution.width << " x "
         << stats.resolution.height << "  " << captured / seconds << " FPS\n"
         << "  Captured: " << captured << "  Skipped: " << stats.frames_skipped
         << "  Rejected: " << rejected << "  Pending: " << pending << '\n';

    if (!stats.intervals_ms.empty()) {
        auto interval = summarize(stats.intervals_ms);
        cout << "  Frame interval (ms)  mean " << interval.mean
             << "  p95 " << interval.p95 << "  max " << interval.maximum << '\n';
    }

    if (!stats.brightness.empty()) {
        cout << "  Mean brightness: " << summarize(stats.brightness).mean << " / 255\n"
             << "  Mean contrast: " << stats.total_contrast / stats.frames_read << '\n'
             << "  Near-black pixels: " << stats.total_dark_percent / stats.frames_read << "%\n";
    }
}

// Use the viewer's matching rule, but leave out the work of drawing a window.
int measure(int left_index, int right_index, std::chrono::seconds duration) {
    using namespace std::chrono_literals;

    CameraStream left_camera(left_index);
    CameraStream right_camera(right_index);
    CameraStats left_stats;
    CameraStats right_stats;
    optional<CameraFrame> left_frame;
    optional<CameraFrame> right_frame;
    std::vector<double> gaps_ms;

    cout << "Warming up for 2 seconds, then measuring for " << duration.count()
         << " seconds. No video is saved." << std::endl;
    std::this_thread::sleep_for(2s);

    auto start = Clock::now();
    while (Clock::now() - start < duration) {
        read_next(left_camera, left_frame, left_stats, start);
        read_next(right_camera, right_frame, right_stats, start);

        auto pair = match_frames(left_frame, right_frame);
        if (pair) {
            auto difference = pair->left.received_at - pair->right.received_at;
            std::chrono::duration<double, std::milli> gap = std::chrono::abs(difference);
            gaps_ms.push_back(gap.count());
        } else {
            // Give the workers time to read the next frame instead of polling continuously.
            std::this_thread::sleep_for(1ms);
        }
    }

    std::chrono::duration<double> elapsed = Clock::now() - start;
    double seconds = elapsed.count();

    cout << std::fixed << std::setprecision(2);
    print_camera(left_index, left_stats, seconds, gaps_ms.size(), left_frame.has_value());
    print_camera(right_index, right_stats, seconds, gaps_ms.size(), right_frame.has_value());

    if (gaps_ms.empty()) {
        std::cerr << "No frames matched during this run.\n";
        return 1;
    }

    auto gap = summarize(gaps_ms);
    cout << "Matched " << gaps_ms.size() << " pairs at " << gaps_ms.size() / seconds << " pairs/s\n"
         << "Arrival gap for matched pairs (ms)  mean " << gap.mean
         << "  p95 " << gap.p95 << "  max " << gap.maximum << '\n';
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::cerr << "Usage: camera_diagnostics <left index> <right index> [seconds]\n";
        return 1;
    }

    try {
        int left_index = parse_number(argv[1]);
        int right_index = parse_number(argv[2]);
        int seconds = argc == 4 ? parse_number(argv[3]) : 60;

        if (left_index == right_index || seconds == 0) {
            throw std::invalid_argument("Choose different cameras and a positive duration.");
        }

        return measure(left_index, right_index, std::chrono::seconds(seconds));
    } catch (const std::exception& error) {
        std::cerr << "Camera diagnostics: " << error.what() << '\n';
        return 1;
    }
}

#include "gain_controller.h"

#include <iostream>
#include <limits>
#include <stdexcept>

using std::cerr;
using std::nullopt;
using std::optional;
using namespace std::chrono_literals;

namespace {
const GainController::TimePoint start{};

// Replay the bedside measurements. Each row uses the gain the webcam actually reported.
bool check_bedside_readings() {
    struct Reading {
        int gain;
        ImageQuality quality;
        optional<int> expected_gain;
    };

    const Reading readings[] = {
        {24,  {0.042,  0.737,  99.984}, 56},
        {60,  {0.826,  2.528,  99.673}, 92},
        {125, {10.543, 12.657, 69.280}, 157},
        {190, {35.170, 29.447, 34.750}, 198},
        {255, {72.380, 49.095, 24.408}, nullopt}
    };

    GainController controller;
    auto time = start;

    for (const Reading& reading : readings) {
        auto gain = controller.update(reading.quality, reading.gain, time);
        if (gain != reading.expected_gain) {
            cerr << "Unexpected recommendation at gain " << reading.gain << '\n';
            return false;
        }

        time += 1s;
    }
    return true;
}

// A brightness of 60 should only prompt an increase if we were already brightening.
bool check_timing_and_hysteresis() {
    GainController controller;
    struct Step {
        std::chrono::milliseconds elapsed;
        double brightness;
        int gain;
        optional<int> expected_gain;
    };

    const Step steps[] = {
        {0ms,    60, 100, nullopt},
        {10ms,   54, 100, 108},
        {259ms,  54, 106, nullopt},
        {260ms,  60, 106, 114},
        {510ms,  65, 114, nullopt},
        {500ms,  20, 114, nullopt},
        {520ms,  60, 114, nullopt},
        {530ms,  96, 114, 106},
        {780ms,  90, 106, 98},
        {1030ms, 85,  98, nullopt},
        {1050ms, 90,  98, nullopt}
    };

    for (const Step& step : steps) {
        ImageQuality frame{step.brightness, 0, 0};
        auto gain = controller.update(frame, step.gain, start + step.elapsed);

        if (gain != step.expected_gain) {
            cerr << "Unexpected recommendation at " << step.elapsed.count() << " ms\n";
            return false;
        }
    }
    return true;
}

// Feed each recommendation back into a simple camera model. The brighter scene
// produces twice the brightness at the same gain, so gain should settle lower.
bool check_feedback_loop() {
    GainController controller;
    int gain = 24;
    auto time = start;

    for (double light_level : {0.3, 0.6}) {
        int adjustments = 0;

        for (int sample = 0; sample < 40; ++sample) {
            double brightness = gain * light_level;
            auto next_gain = controller.update({brightness, 0, 0}, gain, time);
            time += 250ms;

            if (next_gain) {
                gain = *next_gain;
                ++adjustments;
                if (sample >= 30) {
                    cerr << "Gain was still changing at the end of the simulation.\n";
                    return false;
                }
            }
        }

        double final_brightness = gain * light_level;
        if (adjustments == 0 || final_brightness < 65 || final_brightness > 85) {
            cerr << "The controller failed to settle inside the target range.\n";
            return false;
        }

        std::cout << "Simulated gain " << gain << ", brightness " << final_brightness
                  << ", adjustments " << adjustments << '\n';
    }
    return true;
}

// Simulate a lamp turning on while the camera is at maximum gain.
bool check_limits() {
    GainController controller;
    auto black = analyze_image_quality(cv::Mat::zeros(2, 2, CV_8UC3));
    auto white = analyze_image_quality(cv::Mat(2, 2, CV_8UC3, cv::Scalar::all(255)));

    return controller.update(black, 250, start) == 255 &&
           !controller.update(black, 255, start + 250ms) &&
           controller.update(white, 255, start + 500ms) == 223 &&
           controller.update(white, 5, start + 750ms) == 0 &&
           !controller.update(white, 0, start + 1s);
}
}  // namespace

int main() {
    if (!check_bedside_readings() || !check_timing_and_hysteresis() || !check_feedback_loop()) {
        return 1;
    }

    if (!check_limits()) {
        cerr << "Gain must stay between 0 and 255 without repeating a limit.\n";
        return 1;
    }

    GainController controller;
    try {
        controller.update({std::numeric_limits<double>::quiet_NaN(), 0, 0}, 24, start);
        cerr << "Missing brightness should be rejected.\n";
        return 1;
    } catch (const std::invalid_argument&) {
        // Invalid measurements must never trigger a gain adjustment.
    }

    return 0;
}

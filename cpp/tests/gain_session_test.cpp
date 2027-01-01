#include "gain_session.h"

#include <iostream>
#include <stdexcept>
#include <type_traits>

using std::cerr;
using std::runtime_error;
using namespace std::chrono_literals;

namespace {

// Simulate a webcam that rounds gain requests down to the nearest multiple of five.
class SimulatedCamera : public GainDevice {
public:
    CameraSettings current{true, 33300, 24};
    int gain_writes = 0;
    int restores = 0;
    bool fail_setup = false;
    bool fail_write = false;
    bool fail_restore = false;

    CameraSettings settings() const override {
        return current;
    }

    void set_manual_exposure(int exposure_us) override {
        current.automatic_exposure = false;
        current.exposure_us = exposure_us;

        if (fail_setup) {
            throw runtime_error("Camera failed after switching modes.");
        }
    }

    void set_gain(int gain) override {
        if (fail_write) {
            throw runtime_error("Camera rejected a gain change.");
        }

        ++gain_writes;
        current.gain = gain - gain % 5;
    }

    bool restore(const CameraSettings& original) noexcept override {
        ++restores;
        if (fail_restore) {
            return false;
        }
        current = original;
        return true;
    }

    bool restored_once() const {
        return restores == 1 && current.automatic_exposure &&
               current.exposure_us == 33300 && current.gain == 24;
    }
};

const GainController::TimePoint start{};
const ImageQuality dark_room{0.04, 0.74, 99.98};

// Check both the requested gain and the setting the camera actually accepted.
bool check_readback() {
    SimulatedCamera camera;

    {
        GainSession session(camera);
        if (camera.current.automatic_exposure || camera.current.exposure_us != 33300) {
            return false;
        }

        if (session.update(dark_room, start) != 56 || camera.current.gain != 55) {
            return false;
        }

        if (session.update(dark_room, start + 100ms) || camera.gain_writes != 1) {
            return false;
        }

        // The next step starts at 55, so the controller should request 87.
        if (session.update(dark_room, start + 250ms) != 87 || camera.gain_writes != 2) {
            return false;
        }
    }

    return camera.restored_once();
}

// Fail once during setup and once after the controller has already changed the gain.
bool check_failure(bool during_setup) {
    SimulatedCamera camera;
    camera.fail_setup = during_setup;

    try {
        GainSession session(camera);
        session.update(dark_room, start);
        camera.fail_write = true;
        session.update(dark_room, start + 250ms);
    } catch (const runtime_error&) {
        return camera.restored_once() && camera.gain_writes == (during_setup ? 0 : 1);
    }

    return false;
}

// A failed close must be reported. Retrying should work without restoring twice.
bool check_close() {
    SimulatedCamera camera;
    {
        GainSession session(camera);
        camera.fail_restore = true;
        if (session.close()) {
            return false;
        }

        camera.fail_restore = false;
        if (!session.close() || !session.close()) {
            return false;
        }

        try {
            session.update(dark_room, start);
            return false;
        } catch (const std::logic_error&) {
            // A closed session cannot take control of the webcam again.
        }
    }
    return camera.restores == 2 && camera.current.automatic_exposure;
}

// Cameras that start in manual mode should stay in manual mode on exit.
bool check_manual_camera() {
    SimulatedCamera camera;
    camera.current = {false, 10000, 60};
    camera.fail_setup = true;

    {
        GainSession session(camera);
        if (session.update(dark_room, start) != 92 || session.reported_gain() != 60) {
            return false;
        }
    }

    return camera.restores == 1 && !camera.current.automatic_exposure &&
           camera.current.exposure_us == 10000 && camera.current.gain == 60;
}

}  // namespace

int main() {
    static_assert(!std::is_copy_constructible_v<GainSession>);

    if (!check_manual_camera()) {
        cerr << "A manual camera should keep its original exposure mode.\n";
        return 1;
    }

    if (!check_close()) {
        cerr << "Check explicit shutdown and restoration retries.\n";
        return 1;
    }

    if (!check_readback()) {
        cerr << "Check the reported gain, timing, and restoration on normal exit.\n";
        return 1;
    }

    if (!check_failure(true) || !check_failure(false)) {
        cerr << "A camera error should restore the original settings exactly once.\n";
        return 1;
    }

    return 0;
}

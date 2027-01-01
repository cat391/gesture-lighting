#include "gain_session.h"

#include <cstdio>
#include <stdexcept>

// Keep the original exposure time so gain is the only variable we adjust.
GainSession::GainSession(GainDevice& device)
    : device(device), original(device.settings()), last_gain(original.gain) {
    if (!original.automatic_exposure) {
        return;
    }

    try {
        device.set_manual_exposure(original.exposure_us);
    } catch (...) {
        // A failed constructor never runs its destructor. Undo any partial change here.
        close();
        throw;
    }
}

// Restore the camera on normal exit and when an exception leaves the capture loop.
GainSession::~GainSession() {
    close();
}

// A successful close is final. If it fails, the destructor can try again.
bool GainSession::close() noexcept {
    if (active && !device.restore(original)) {
        std::fputs("Could not restore the original camera settings.\n", stderr);
        return false;
    }

    active = false;
    return true;
}

// The camera can round a request, so use its actual gain for the next decision.
std::optional<int> GainSession::update(const ImageQuality& quality,
                                       GainController::TimePoint captured_at) {
    if (!active) {
        throw std::logic_error("Cannot adjust a closed gain session.");
    }

    CameraSettings current = device.settings();
    if (current.automatic_exposure) {
        throw std::runtime_error("The camera is still controlling exposure automatically.");
    }

    last_gain = current.gain;
    auto requested_gain = controller.update(quality, last_gain, captured_at);
    if (requested_gain) {
        device.set_gain(*requested_gain);
    }

    return requested_gain;
}

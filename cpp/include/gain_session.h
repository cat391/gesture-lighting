#pragma once

#include "gain_controller.h"

// Keep the camera's original mode and exposure alongside its gain.
// The C270 requires manual exposure mode before we can adjust gain.
struct CameraSettings {
    bool automatic_exposure;
    int exposure_us;
    int gain;
};

// Each platform handles its own camera controls behind this interface.
class GainDevice {
public:
    virtual ~GainDevice() = default;

    virtual CameraSettings settings() const = 0;
    virtual void set_manual_exposure(int exposure_us) = 0;
    virtual void set_gain(int gain) = 0;
    virtual bool restore(const CameraSettings& original) noexcept = 0;
};

// The caller owns the device and must keep it alive until the session ends.
class GainSession {
public:
    explicit GainSession(GainDevice& device);
    ~GainSession();

    // Only one session should be responsible for restoring these settings.
    GainSession(const GainSession&) = delete;
    GainSession& operator=(const GainSession&) = delete;

    // Return the gain requested this frame, or no value if it stayed unchanged.
    std::optional<int> update(const ImageQuality& quality, GainController::TimePoint captured_at);

    int reported_gain() const { return last_gain; }

    // Explicit shutdown lets the viewer report a failed restoration to the caller.
    bool close() noexcept;

private:
    GainDevice& device;
    CameraSettings original;
    GainController controller;

    int last_gain;
    bool active = true;
};

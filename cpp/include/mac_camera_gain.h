#pragma once

#include "gain_session.h"

#include <memory>

// Match the OpenCV camera index to a C270 before allowing any USB writes.
std::unique_ptr<GainDevice> open_mac_camera_gain(int index);

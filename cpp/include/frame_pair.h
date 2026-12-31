#pragma once

#include "camera_stream.h"

struct FramePair {
    CameraFrame left;
    CameraFrame right;
};

// Drop the older frame if the two cameras delivered their images too far apart.
std::optional<FramePair> match_frames(std::optional<CameraFrame>& left,
                                      std::optional<CameraFrame>& right);

#pragma once

#include "camera_stream.h"

// One frame from each camera, matched by when OpenCV finished reading them.
struct FramePair {
    CameraFrame left;
    CameraFrame right;
};

// A match takes both frames. Otherwise, keep the newer frame for the next call.
std::optional<FramePair> match_frames(std::optional<CameraFrame>& left_frame,
                                      std::optional<CameraFrame>& right_frame);

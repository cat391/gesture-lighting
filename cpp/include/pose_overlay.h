#pragma once

#include "pose.h"

// Draw directly on the preview once inference has finished reading the frame.
void draw_skeleton(cv::Mat& frame, const Pose& pose);

#include "frame_pair.h"

#include <utility>

using std::nullopt;
using std::optional;

// Pair frames that arrived within 25 ms of each other, including the limit.
optional<FramePair> match_frames(optional<CameraFrame>& left_frame,
                                 optional<CameraFrame>& right_frame) {
    using namespace std::chrono_literals;

    constexpr auto maximum_gap = 25ms;

    if (!left_frame || !right_frame) {
        return nullopt;
    }

    // A positive gap means the left frame arrived later, so the right one is older.
    auto arrival_gap = left_frame->received_at - right_frame->received_at;

    if (arrival_gap > maximum_gap) {
        right_frame.reset();
        return nullopt;
    }

    if (arrival_gap < -maximum_gap) {
        left_frame.reset();
        return nullopt;
    }

    FramePair pair{std::move(*left_frame), std::move(*right_frame)};

    // Moving the frames leaves both optionals engaged. Clear them so the
    // viewer knows to fetch a fresh image from each camera.
    left_frame.reset();
    right_frame.reset();

    return pair;
}

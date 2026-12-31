#include "frame_pair.h"

#include <utility>

using std::nullopt;
using std::optional;

optional<FramePair> match_frames(optional<CameraFrame>& left, optional<CameraFrame>& right) {
    using namespace std::chrono_literals;
    constexpr auto maximum_gap = 25ms;

    if (!left || !right) {
        return nullopt;
    }

    auto gap = left->received_at - right->received_at;
    if (gap > maximum_gap) {
        right.reset();
        return nullopt;
    }
    if (gap < -maximum_gap) {
        left.reset();
        return nullopt;
    }

    FramePair pair{std::move(*left), std::move(*right)};
    left.reset();
    right.reset();
    return pair;
}

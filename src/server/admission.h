#pragma once

#include <cstddef>
#include <limits>

namespace bnk {

// The admission capacity in bytes: the KV budget pool (summed over GPUs) times the safety margin.
// A zero total means the engine does no budget accounting, so the capacity is unbounded and admission
// is by free slot alone.
inline size_t kv_capacity_bytes(size_t total, double safety) {
    return total ? static_cast<size_t>(static_cast<double>(total) * safety)
                 : std::numeric_limits<size_t>::max();
}

// Whether one more reservation fits: the reserved bytes of everything in flight plus this request's
// worst-case cost must stay within the capacity. Written overflow-safe (capacity is the sentinel
// maximum for engines without budget accounting).
inline bool kv_admission_fits(size_t reserved, size_t need, size_t capacity) {
    return capacity == std::numeric_limits<size_t>::max() || (need <= capacity && reserved <= capacity - need);
}

}  // namespace bnk

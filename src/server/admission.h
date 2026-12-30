#pragma once

#include <cstddef>
#include <limits>
#include <vector>

namespace bnk {

// The admission capacity in bytes for one stage: its KV budget-pool limit times the safety margin.
// A zero limit means the engine does no budget accounting on that stage, so the capacity is unbounded
// and admission is by free slot alone.
inline size_t kv_capacity_bytes(size_t limit, double safety) {
    return limit ? static_cast<size_t>(static_cast<double>(limit) * safety)
                 : std::numeric_limits<size_t>::max();
}

// Clamp a configured safety margin into (0, 1]: a non-positive or NaN value falls back to the default,
// a value above 1 would silently promise more than the pool holds, so it clamps to 1.
inline double kv_clamp_safety(double safety) {
    if (!(safety > 0)) return 0.90;
    return safety > 1 ? 1.0 : safety;
}

// Saturating addition for reservation sums: huge adversarial sizes saturate instead of wrapping.
inline size_t kv_saturating_add(size_t a, size_t b) {
    const size_t mx = std::numeric_limits<size_t>::max();
    return mx - a < b ? mx : a + b;
}

// Whether one more reservation fits one stage: the reserved bytes of everything in flight plus this
// request's worst-case cost must stay within the stage capacity. Written overflow-safe.
inline bool kv_admission_fits(size_t reserved, size_t need, size_t capacity) {
    return capacity == std::numeric_limits<size_t>::max() || (need <= capacity && reserved <= capacity - need);
}

// The per-stage check: every stage must fit against its own limit (the allocator enforces per stage,
// so a summed check across stages is unsound when stages are unbalanced). The three vectors must have
// the same length; a mismatch is treated as "does not fit" (the engine's cost model is broken, and
// failing closed here only delays admission until the reserved set drains).
inline bool kv_admission_fits_all(const std::vector<size_t> & reserved, const std::vector<size_t> & need,
                                  const std::vector<size_t> & capacity) {
    if (reserved.size() != need.size() || reserved.size() != capacity.size()) return false;
    for (size_t i = 0; i < reserved.size(); ++i)
        if (!kv_admission_fits(reserved[i], need[i], capacity[i])) return false;
    return true;
}

// The worst-case token count one request reserves: prompt + max_tokens, saturated and clamped to the
// context (a conversation can never occupy more cells than the context holds).
inline size_t kv_reservation_tokens(size_t prompt_tokens, long long max_tokens, size_t max_ctx) {
    const size_t mt = max_tokens > 0 ? static_cast<size_t>(max_tokens) : 0;
    const size_t total = kv_saturating_add(prompt_tokens, mt);
    return total < max_ctx ? total : max_ctx;
}

}  // namespace bnk

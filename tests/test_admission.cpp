// CPU-only: c++ -std=c++17 -Isrc tests/test_admission.cpp -o test_admission
#include "server/admission.h"

#include <cstdio>
#include <limits>

namespace {

int failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    const size_t gib = size_t{1} << 30;
    const size_t mx = std::numeric_limits<size_t>::max();

    // No budget accounting (total == 0): the capacity is unbounded and everything fits.
    check(bnk::kv_capacity_bytes(0, 0.90) == mx, "zero total must be unbounded");
    check(bnk::kv_admission_fits(mx / 2, mx / 2, mx), "unbounded capacity admits any reservation");

    // The safety margin scales the pool.
    check(bnk::kv_capacity_bytes(10 * gib, 0.90) == 9 * gib, "90% of 10 GiB is 9 GiB");
    check(bnk::kv_capacity_bytes(10 * gib, 1.0) == 10 * gib, "100% keeps the pool whole");
    check(bnk::kv_capacity_bytes(10 * gib, 0.0) == 0, "0% admits nothing");

    // Exact-fit boundary: reserved + need == capacity fits, one byte over does not.
    const size_t cap = 9 * gib;
    check(bnk::kv_admission_fits(0, cap, cap), "a reservation equal to the capacity fits");
    check(!bnk::kv_admission_fits(0, cap + 1, cap), "one byte over the capacity does not fit");
    check(bnk::kv_admission_fits(4 * gib, 5 * gib, cap), "reserved + need == capacity fits");
    check(!bnk::kv_admission_fits(4 * gib, 5 * gib + 1, cap), "reserved + need over capacity does not fit");
    check(!bnk::kv_admission_fits(cap + 1, 0, cap), "already over capacity admits nothing more");

    // Overflow must never wrap into a false fit.
    check(!bnk::kv_admission_fits(mx - 1, mx - 1, mx - 2), "huge reservations must not wrap");
    check(bnk::kv_admission_fits(mx - 2, 0, mx - 2), "zero need fits an exact remainder");

    // A stream of admissions and releases against a fixed capacity (the serve loop's arithmetic):
    // four 180k-token-class reservations of 2 GiB each in a 9 GiB pool; the fifth waits until one ends.
    size_t reserved = 0;
    const size_t two_gib = 2 * gib;
    for (int i = 0; i < 4; ++i) {
        check(bnk::kv_admission_fits(reserved, two_gib, cap), "the first four reservations fit");
        reserved += two_gib;
    }
    check(!bnk::kv_admission_fits(reserved, two_gib, cap), "the fifth reservation waits");
    reserved -= two_gib;   // one generation finishes and releases its reservation
    check(bnk::kv_admission_fits(reserved, two_gib, cap), "after a release the fifth fits");

    if (failures) std::fprintf(stderr, "%d check(s) failed\n", failures);
    return failures ? 1 : 0;
}

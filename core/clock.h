// Clocks, in seconds. Not <chrono>: as C++20 it has time zones and formats too, which nvcc reads three
// times, for about half a second of every build.
#pragma once
#include <ctime>

inline double seconds_of(clockid_t clock) {
    timespec t;
    clock_gettime(clock, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}
inline double seconds_now() { return seconds_of(CLOCK_MONOTONIC); }  // only goes forward: for durations
inline double unix_time() { return seconds_of(CLOCK_REALTIME); }

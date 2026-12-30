// splitmix64: its whole state is one number, which a saved run keeps.
#pragma once
#include <cstdint>

struct Random {
    uint64_t state = 0;
    uint64_t next() {
        uint64_t z = state += 0x9e3779b97f4a7c15;
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9;
        z = (z ^ z >> 27) * 0x94d049bb133111eb;
        return z ^ z >> 31;
    }
    uint64_t below(uint64_t n) { return uint64_t((unsigned __int128)next() * n >> 64); }
    float uniform() { return (next() >> 40) * 0x1p-24f; }  // from 0 to below 1
};

// The newest positions of self-play, on the GPU, and batches drawn from them.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "files.h"
#include "game.h"
#include "gpu.h"

// Hyperbolic auto-scaling replay window: W(N) = max_buffer * N / (buffer_half + N).
// Exact slope 1 at N = 0 when buffer_half == max_buffer; returns max_buffer when buffer_half <= 0.
inline int buffer_window(int max_buffer, int buffer_half, int64_t seen) {
    if (buffer_half <= 0) return max_buffer;
    if (seen <= 0) return 0;
    const double b = double(max_buffer), h = double(buffer_half), n = double(seen);
    return std::clamp(int(std::llround(b * n / (h + n))), 1, max_buffer);
}

namespace replay {
constexpr int THREADS = 64;  // a block

// random bits for each `key`, `use` and `n`
__device__ inline uint64_t mix(uint64_t key, uint32_t use, uint32_t n) {
    uint64_t z = key ^ (uint64_t(use) << 32 | n);
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9;
    z = (z ^ z >> 27) * 0x94d049bb133111eb;
    return z ^ z >> 31;
}

// Number n of a shuffle of the numbers below `size`, another one for each key: a Feistel network,
// which maps no two numbers to one. It shuffles the numbers of an even count of bits, so one that
// lands at `size` or above goes on until it doesn't
__device__ inline uint32_t shuffled(uint32_t n, uint32_t size, uint64_t key) {
    int half = 1;
    while (uint64_t(size) > 1ull << 2 * half) half++;
    const uint32_t mask = (1u << half) - 1;
    do {
        uint32_t left = n >> half, right = n & mask;
        for (int round = 0; round < 6; round++) {
            const uint32_t next = left ^ (uint32_t(mix(key, round, right)) & mask);
            left = right, right = next;
        }
        n = left << half | right;
    } while (n >= size);
    return n;
}

template <class G>
__global__ void k_draw(const Sample<G>* rows, int capacity, int oldest, int size, uint64_t key, int count,
                       Sample<G>* out) {
    const int n = blockIdx.x * THREADS + threadIdx.x;
    if (n >= count) return;
    const Sample<G>& from = rows[(uint32_t(oldest) + shuffled(n, size, key)) % capacity];
    const int symmetry = mix(key, 6, n) % G::SYMMETRIES;
    Sample<G>& to = out[n];
    to.input = G::turn(from.input, symmetry);
    to.result = from.result, to.search_value = from.search_value;
    G::turn_labels(from.labels, symmetry, to.labels);
    for (uint8_t& eight : to.legal) eight = 0;
    for (int a = 0; a < G::ACTIONS; a++) {
        const int turned = G::turn_action(a, symmetry);
        to.policy[turned] = from.policy[a];
        to.legal[turned / 8] |= from.is_legal(a) << turned % 8;
    }
}
}  // namespace replay

template <GameLike G>
class Replay {
  public:
    explicit Replay(int capacity) : capacity(capacity), rows(device<Sample<G>>(capacity)) {}

    void add(const Sample<G>* samples, int count) {  // from the host; the oldest go when it is full
        if (count > capacity) samples += count - capacity, count = capacity;
        const int first = std::min(count, capacity - next);
        to_device(rows + next, samples, first), to_device(rows, samples + first, count - first);
        next = (next + count) % capacity, held = std::min(held + count, capacity);
    }
    void trim(int limit) {  // drop the oldest so at most `limit` stay; O(1), no copies
        held = std::min(held, std::clamp(limit, 0, capacity));
    }
    int size() const { return held; }
    // `count` different positions, each through a random one of the game's symmetries, to `out` on
    // the GPU. The draw depends on `random` alone, and doesn't wait for the GPU
    void draw(Random& random, int count, Sample<G>* out) {
        if (count > held) throw std::runtime_error("a draw of more positions than the replay buffer holds");
        LAUNCH(blocks_of(count, replay::THREADS), replay::THREADS, replay::k_draw<G>, rows, capacity, oldest(), held,
               random.next(), count, out);
    }
    // Saves the positions, oldest first, or adds the saved ones. The capacity may be another one
    void keep(StateFile& file) {
        int count = held;
        file("positions", &count, 1);
        std::vector<Sample<G>> piece;
        for (int i = 0; i < count; i += piece.size()) {
            piece.resize(std::min(count - i, 1 << 16));
            const int n = piece.size(), at = (oldest() + i) % capacity, first = std::min(n, capacity - at);
            if (file.saving) {
                CHECK_CUDA(cudaMemcpy(piece.data(), rows + at, first * sizeof(piece[0]), cudaMemcpyDeviceToHost));
                CHECK_CUDA(cudaMemcpy(&piece[first], rows, (n - first) * sizeof(piece[0]), cudaMemcpyDeviceToHost));
            }
            file("some of them", piece.data(), n);
            if (!file.saving) add(piece.data(), n);
        }
    }

  private:
    int oldest() const { return (next + capacity - held) % capacity; }

    const int capacity;
    Sample<G>* rows;
    int next = 0, held = 0;  // the row the next position goes to, and how many there are
};

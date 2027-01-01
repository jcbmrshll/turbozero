// The part of CUDA that the core uses, on a CPU: gpu.h includes it when g++ builds a program and not
// nvcc. Kernels are the same source. LAUNCH calls one once for each thread of each block. Blocks are
// shared out over the CPU's threads, and a block's own threads run in order, so the bits don't
// depend on how many CPUs there are.
#pragma once
#include <math.h>  // and not cmath: kernels call sqrt, exp and others without std::

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "search_threads.h"

#define __global__
#define __device__
#define __managed__
#define __forceinline__ inline
using std::max, std::min;

struct Index {
    int x;
};
inline constinit thread_local Index blockIdx{}, blockDim{}, threadIdx{};

inline Threads& cpu_threads() {
    static Threads threads(cpus());
    return threads;
}

template <class Kernel, class... Args>
void launch(int blocks, int threads, Kernel kernel, Args... args) {
    cpu_threads().each(blocks, [&](int block) {
        blockIdx.x = block, blockDim.x = threads;
        for (int t = 0; t < threads; t++) threadIdx.x = t, kernel(args...);
    }, 1);
}
#define LAUNCH(blocks, threads, kernel, ...) \
    launch(blocks, threads, [](auto... args) { kernel(args...); }, __VA_ARGS__)

struct Graph {  // nothing to gain from recording, nor from batches of the same size
    static constexpr bool REPLAYS = false;
    template <class F>
    void run(const void*, F launches) { launches(); }
    void record_again() {}
};

struct GpuWork {
    GpuWork() {}
    static double seconds() { return pretended; }
    static inline double pretended = NAN;  // there is no GPU, but a test may say that there is
};

template <int THREADS, class T>
bool block_sum(T& value) {
    static thread_local T values[THREADS];
    values[threadIdx.x] = value;
    if (threadIdx.x < THREADS - 1) return false;
    value = {};
    for (T v : values) value += v;
    return true;
}

// Memory, and calls with nothing to wait for. 0 is success; only memory can fail
#define CHECK_CUDA(call)                                                                        \
    do {                                                                                        \
        if (call) fprintf(stderr, "%s:%d: %s: out of memory\n", __FILE__, __LINE__, #call), exit(1); \
    } while (0)
enum { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };
using cudaEvent_t = int;
using cudaStream_t = int;
inline cudaStream_t stream() { return 0; }
template <class T>
int cudaMalloc(T** p, size_t bytes) {
    *p = static_cast<T*>(aligned_alloc(64, bytes / 64 * 64 + 64));
    return !*p;
}
template <class T>
int cudaMallocHost(T** p, size_t bytes) { return cudaMalloc(p, bytes); }
inline int cudaFree(void* p) { return free(p), 0; }
inline int cudaMemset(void* p, int byte, size_t bytes) { return memset(p, byte, bytes), 0; }
inline int cudaMemcpy(void* to, const void* from, size_t bytes, int) { return memcpy(to, from, bytes), 0; }
inline int cudaMemcpyAsync(void* to, const void* from, size_t bytes, int, cudaStream_t) { return memcpy(to, from, bytes), 0; }
inline int cudaEventCreate(cudaEvent_t*) { return 0; }
inline int cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
enum { cudaErrorNotReady = 1 };
inline int cudaEventQuery(cudaEvent_t) { return 0; }
inline int cudaEventSynchronize(cudaEvent_t) { return 0; }
inline int cudaDeviceSynchronize() { return 0; }

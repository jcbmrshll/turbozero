// Memory on the GPU, launches, and errors: any failed CUDA or cuBLAS call ends the program, saying
// where. Without nvcc, all of it on the CPU (cpu.h).
#pragma once
#include "real.h"

#ifndef __CUDACC__
#include "cpu.h"
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

inline void cuda_failed(cudaError_t e, const char* call, const char* file, int line) {
    fprintf(stderr, "%s:%d: %s: %s\n", file, line, call, cudaGetErrorString(e));
    if (e >= cudaErrorStreamCaptureUnsupported && e <= cudaErrorStreamCaptureWrongThread)
        fprintf(stderr, "This was while a network's launches were recorded. Its forward() and backward() may not wait for "
                        "the GPU, nor copy to or from the host, and all they do must be on stream(): see "
                        "core/network.h\n");
    exit(1);
}
#define CHECK_CUDA(call)                                                                            \
    do {                                                                                            \
        if (const cudaError_t e_ = (call); e_ != cudaSuccess) cuda_failed(e_, #call, __FILE__, __LINE__); \
    } while (0)
#define CHECK_BLAS(call)                                                                            \
    do {                                                                                            \
        if (const cublasStatus_t e_ = (call); e_ != CUBLAS_STATUS_SUCCESS) {                        \
            const char* why = e_ == CUBLAS_STATUS_ALLOC_FAILED ? "out of memory, " : "";            \
            fprintf(stderr, "%s:%d: %s: %scuBLAS status %d\n", __FILE__, __LINE__, #call, why, e_); \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)

// The stream of every launch: a graph can't record the default one, where copies to and from the host
// go. Those wait for what was launched before, and launches for them
inline cudaStream_t stream() {
    static const cudaStream_t stream = [] {
        cudaStream_t s;
        CHECK_CUDA(cudaStreamCreate(&s));
        return s;
    }();
    return stream;
}
// launches kernel (in parentheses if its name has a comma) on `blocks` blocks of `threads`
#define LAUNCH(blocks, threads, kernel, ...)                       \
    do {                                                           \
        kernel<<<(blocks), (threads), 0, stream()>>>(__VA_ARGS__); \
        CHECK_CUDA(cudaPeekAtLastError());                         \
    } while (0)

// How long the GPU works, by its own clock: what is launched while a GpuWork lives counts from when the GPU gets
// to it until it is done. The host may not wait for anything in between, and what is launched outside of one
// doesn't count
class GpuWork {
  public:
    GpuWork() {
        seconds();
        if (next - oldest == MOST) {
            CHECK_CUDA(cudaEventSynchronize(at(oldest).to));
            seconds();
        }
        CHECK_CUDA(cudaEventRecord(at(next).from, stream()));
    }
    GpuWork(const GpuWork&) = delete;
    ~GpuWork() { CHECK_CUDA(cudaEventRecord(at(next++).to, stream())); }
    static double seconds() {  // of all that is done so far
        static double sum = 0;
        for (; oldest < next && cudaEventQuery(at(oldest).to) != cudaErrorNotReady; oldest++) {
            float ms;
            CHECK_CUDA(cudaEventElapsedTime(&ms, at(oldest).from, at(oldest).to));
            sum += ms / 1000;
        }
        return sum;
    }

  private:
    static constexpr int MOST = 512;  // under way
    struct Events {
        cudaEvent_t from, to;
        Events() {
            CHECK_CUDA(cudaEventCreate(&from));
            CHECK_CUDA(cudaEventCreate(&to));
        }
    };
    static Events& at(size_t i) {
        static std::vector<Events> events(MOST);  // made when first used, as a program may fork before
        return events[i % MOST];
    }
    static inline size_t oldest = 0, next = 0;
};

// Launches that are the same every time, recorded once and then replayed. A kernel then starts about
// 0.5 us after the one before, and not 2. `launches` runs when recorded and never again: what it
// launches keeps its arguments, so what changes must be in the GPU's memory. It is recorded anew if
// `batch`, which they read, is another array than before
class Graph {
  public:
    static constexpr bool REPLAYS = true;
    Graph() = default;
    Graph(const Graph&) = delete;
    ~Graph() { forget(); }
    template <class F>
    void run(const void* batch, F launches) {
        if (batch != recorded) record(launches), recorded = batch;
        CHECK_CUDA(cudaGraphLaunch(graph, stream()));
    }
    void record_again() { recorded = nullptr; }  // at the next run, as other launches or arguments are due

  private:
    void forget() {
        if (graph) CHECK_CUDA(cudaGraphExecDestroy(graph));
        graph = nullptr;
    }
    template <class F>
    void record(F launches) {
        forget();
        cudaGraph_t list;
        CHECK_CUDA(cudaStreamBeginCapture(stream(), cudaStreamCaptureModeGlobal));
        launches();
        CHECK_CUDA(cudaStreamEndCapture(stream(), &list));
        CHECK_CUDA(cudaGraphInstantiate(&graph, list, 0));
        CHECK_CUDA(cudaGraphDestroy(list));
    }
    cudaGraphExec_t graph = nullptr;
    const void* recorded = nullptr;
};

// Adds up what each of a block's THREADS threads has in `value`. True in one of them, whose value is
// then the sum
template <int THREADS, class T>
__device__ bool block_sum(T& value) {
    __shared__ T values[THREADS];
    values[threadIdx.x] = value;
    __syncthreads();
    if (threadIdx.x) return false;
    value = {};
    for (T v : values) value += v;
    return true;
}
#endif

HD inline int blocks_of(size_t n, int size) { return int((n + size - 1) / size); }

// Networks and trainers keep what device() gives them for good. A Scope frees, at its end, all that was
// given since it began: make it before them, so that it ends after them
class Scope {
  public:
    Scope() : first(given.size()) {}
    Scope(const Scope&) = delete;
    ~Scope() {
        CHECK_CUDA(cudaDeviceSynchronize());
        for (; given.size() > first; given.pop_back()) CHECK_CUDA(cudaFree(given.back()));
    }
    static inline std::vector<void*> given;

  private:
    const size_t first;
};

template <class T>
T* device(size_t n) {  // n zeros
    void* p;
    CHECK_CUDA(cudaMalloc(&p, n * sizeof(T)));
    Scope::given.push_back(p);
    CHECK_CUDA(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T>
std::vector<T> to_host(const T* p, size_t n) {
    std::vector<T> v(n);
    CHECK_CUDA(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template <class T>
void to_device(T* p, const T* host, size_t n) {
    CHECK_CUDA(cudaMemcpy(p, host, n * sizeof(T), cudaMemcpyHostToDevice));
}

// out[j] = the sum of part[row, j] over the rows, j < width. Of 64 rows at a time, then of 64 of those
// sums, so always in the same order. `scratch` has room for rows / 64 + 2 rows
static __global__ void k_sum_rows(const real_t* __restrict__ part, int rows, int width, real_t* __restrict__ out) {
    const int across = blocks_of(width, 256), group = blockIdx.x / across, from = group * 64;
    const int j = blockIdx.x % across * 256 + threadIdx.x;
    if (j >= width) return;
    real_t sum = 0;
#pragma unroll
    for (int i = 0; i < 64; i++)
        if (from + i < rows) sum += part[size_t(from + i) * width + j];
    out[size_t(group) * width + j] = sum;
}
inline void sum_rows(const real_t* part, int rows, int width, real_t* scratch, real_t* out) {
    while (true) {
        const int left = blocks_of(rows, 64);
        real_t* to = left == 1 ? out : scratch;
        LAUNCH(blocks_of(width, 256) * left, 256, k_sum_rows, part, rows, width, to);
        if (left == 1) return;
        part = to, scratch += size_t(left) * width, rows = left;
    }
}

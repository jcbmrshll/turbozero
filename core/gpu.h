// Memory on the GPU, launches, and errors: any failed CUDA or cuBLAS call ends the program, saying
// where. Without nvcc, all of it on the CPU (cpu.h).
#pragma once
#ifndef __CUDACC__
#include "cpu.h"
#else
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(call)                                                                            \
    do {                                                                                            \
        if (const cudaError_t e_ = (call); e_ != cudaSuccess) {                                     \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(e_));  \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)
#define CHECK_BLAS(call)                                                                            \
    do {                                                                                            \
        if (const cublasStatus_t e_ = (call); e_ != CUBLAS_STATUS_SUCCESS) {                        \
            const char* why = e_ == CUBLAS_STATUS_ALLOC_FAILED ? "out of memory, " : "";            \
            fprintf(stderr, "%s:%d: %s: %scuBLAS status %d\n", __FILE__, __LINE__, #call, why, e_); \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)
// launches kernel (in parentheses if its name has a comma) on `blocks` blocks of `threads`
#define LAUNCH(blocks, threads, kernel, ...)          \
    do {                                              \
        kernel<<<(blocks), (threads)>>>(__VA_ARGS__); \
        CHECK_CUDA(cudaPeekAtLastError());            \
    } while (0)

// Adds up what each of a block's THREADS threads has in `value`. True in one of them, whose value is
// then the sum
template <int THREADS, class T>
__device__ bool block_sum(T& value) {
    __shared__ T values[THREADS];
    values[threadIdx.x] = value;
    __syncthreads();
    if (threadIdx.x) return false;
    value = 0;
    for (T v : values) value += v;
    return true;
}
#endif

inline int blocks_of(size_t n, int size) { return int((n + size - 1) / size); }

template <class T>
T* device(size_t n) {  // n zeros
    void* p;
    CHECK_CUDA(cudaMalloc(&p, n * sizeof(T)));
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

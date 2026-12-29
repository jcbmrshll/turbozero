// The product of two matrices: cuBLAS's on the GPU, a loop of our own on the CPU.
//
//     gemm(op_a, op_b, m, n, k, a, lda, b, ldb, c, keep)    c = op_a(a) op_b(b) + keep * c
//
// An op is 'N', or 'T' for the transpose. BLAS counts a matrix's columns first: our (rows, channels)
// is its channels x rows, and c is m x n.
#pragma once
#include "gpu.h"
#include "real.h"

#ifdef __CUDACC__
class Blas {
  public:
    // On stream(), a product can be recorded in a Graph: its coefficients, on the host, are kept as they
    // were. Its bits are the same every time only as long as all products are on one stream
    Blas() {
        CHECK_BLAS(cublasCreate(&handle));
        CHECK_BLAS(cublasSetStream(handle, stream()));
    }
    template <class In, class Out>
    void gemm(char op_a, char op_b, int m, int n, int k, const In* a, int lda, const In* b, int ldb, Out* c,
              real_t keep = 0) {
        constexpr auto type = []<class T>(T*) {
            return sizeof(T) == 2 ? CUDA_R_16BF : sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_64F;
        };
        constexpr auto op = [](char c) { return c == 'T' ? CUBLAS_OP_T : CUBLAS_OP_N; };
        constexpr auto sums = sizeof(real_t) == 8 ? CUBLAS_COMPUTE_64F : CUBLAS_COMPUTE_32F;
        const real_t one = 1;
        CHECK_BLAS(cublasGemmEx(handle, op(op_a), op(op_b), m, n, k, &one, a, type((In*)0), lda, b, type((In*)0), ldb,
                                &keep, c, type((Out*)0), m, sums, CUBLAS_GEMM_DEFAULT));
    }

  private:
    cublasHandle_t handle;
};
#else
class Blas {
    typedef real_t Vector __attribute__((vector_size(64)));
    static constexpr int WIDE = 64 / sizeof(real_t), VECTORS = 2;
    static constexpr int ROWS = VECTORS * WIDE, COLUMNS = 12;  // of c at a time: their sums stay in registers
    static constexpr int DEEP = 256;                           // of k at a time: their part of a stays in the cache
    static constexpr int GROUP = 8 * COLUMNS;                  // ROWS x GROUP of c are a thread's piece of work

  public:
    void gemm(char op_a, char op_b, int m, int n, int k, const real_t* a, int lda, const real_t* b, int ldb, real_t* c,
              real_t keep = 0) {
        const size_t a_row = op_a == 'T' ? lda : 1, a_k = op_a == 'T' ? 1 : lda;  // steps in memory
        const size_t b_column = op_b == 'T' ? 1 : ldb, b_k = op_b == 'T' ? ldb : 1;
        const int across = blocks_of(m, ROWS);
        cpu_threads().each(across * blocks_of(n, GROUP), [&](int piece) {
            const int row = piece % across * ROWS, rows = std::min(ROWS, m - row);
            const int first = piece / across * GROUP, last = std::min(first + GROUP, n);
            alignas(64) real_t part[DEEP][ROWS] = {};  // of a; zeros after its last row
            for (int from = 0; from < k; from += DEEP) {
                const int deep = std::min(DEEP, k - from);
                for (int i = 0; i < deep; i++)
                    for (int r = 0; r < rows; r++) part[i][r] = a[(row + r) * a_row + (from + i) * a_k];
                for (int column = first; column < last;) {
                    const real_t* at = b + column * b_column + from * b_k;
                    real_t* to = c + size_t(column) * m + row;
                    const bool all = last - column >= COLUMNS;
                    (all ? tile<COLUMNS> : tile<1>)(part, at, b_column, b_k, deep, to, m, rows, from ? 1 : keep);
                    column += all ? COLUMNS : 1;
                }
            }
        }, 1);
    }

  private:
    template <int N>  // columns
    static void tile(const real_t (*a)[ROWS], const real_t* b, size_t b_column, size_t b_k, int deep, real_t* c, int m,
                     int rows, real_t keep) {
        Vector sums[N][VECTORS] = {};
        for (int i = 0; i < deep; i++, b += b_k)
#pragma GCC unroll 16
            for (int j = 0; j < N; j++)
#pragma GCC unroll 4
                for (int v = 0; v < VECTORS; v++)
                    sums[j][v] += reinterpret_cast<const Vector*>(a[i])[v] * b[j * b_column];
        for (int j = 0; j < N; j++)
            for (int r = 0; r < rows; r++) {
                real_t& to = c[size_t(j) * m + r];
                to = sums[j][r / WIDE][r % WIDE] + (keep == 0 ? 0 : keep * to);  // with 0, c may start as anything
            }
    }
};
#endif

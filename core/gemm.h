// The product of two matrices: cuBLAS's on the GPU, a loop of our own on the CPU.
//
//     gemm(op_a, op_b, m, n, k, a, lda, b, ldb, c, keep, ldc)    c = op_a(a) op_b(b) + keep * c
//
// An op is 'N', or 'T' for the transpose. BLAS counts a matrix's columns first: our (rows, channels)
// is its channels x rows, and c is m x n, its columns ldc apart, or m if that isn't given.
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
    Blas(const Blas&) = delete;
    ~Blas() { CHECK_BLAS(cublasDestroy(handle)); }
    template <class In, class Out>
    void gemm(char op_a, char op_b, int m, int n, int k, const In* a, int lda, const In* b, int ldb, Out* c,
              real_t keep = 0, int ldc = 0) {
        constexpr auto type = []<class T>(T*) {
            return sizeof(T) == 2 ? CUDA_R_16BF : sizeof(T) == 4 ? CUDA_R_32F : CUDA_R_64F;
        };
        constexpr auto op = [](char c) { return c == 'T' ? CUBLAS_OP_T : CUBLAS_OP_N; };
        constexpr auto sums = sizeof(real_t) == 8 ? CUBLAS_COMPUTE_64F : CUBLAS_COMPUTE_32F;
        const real_t one = 1;
        CHECK_BLAS(cublasGemmEx(handle, op(op_a), op(op_b), m, n, k, &one, a, type((In*)0), lda, b, type((In*)0), ldb,
                                &keep, c, type((Out*)0), ldc ? ldc : m, sums, CUBLAS_GEMM_DEFAULT));
    }

  private:
    cublasHandle_t handle;
};
#else
class Blas {
    // These fit the CPU: ROWS x COLUMNS of c at a time, whose sums stay in its 32 registers, or 16 without
    // AVX-512; DEEP of k at a time, whose part of a stays in the first cache, of 32 KB or more
#ifdef __AVX512F__
    static constexpr int BYTES = 64, COLUMNS = 12;
#else
    static constexpr int BYTES = 32, COLUMNS = 6;
#endif
    typedef real_t Vector __attribute__((vector_size(BYTES)));
    static constexpr int WIDE = BYTES / sizeof(real_t), VECTORS = 2, ROWS = VECTORS * WIDE, DEEP = 256;
    static constexpr int GROUP = 32 * COLUMNS;  // ROWS x GROUP of c are a thread's piece of work

  public:
    void gemm(char op_a, char op_b, int m, int n, int k, const real_t* a, int lda, const real_t* b, int ldb, real_t* c,
              real_t keep = 0, int ldc = 0) {
        if (!ldc) ldc = m;
        const size_t a_row = op_a == 'T' ? lda : 1, a_k = op_a == 'T' ? 1 : lda;  // steps in memory
        const size_t b_column = op_b == 'T' ? 1 : ldb, b_k = op_b == 'T' ? ldb : 1;
        const int across = blocks_of(m, ROWS);
        cpu_threads().each(across * blocks_of(n, GROUP), [&](int piece) {
            const int row = piece % across * ROWS, rows = std::min(ROWS, m - row);
            const int first = piece / across * GROUP, last = std::min(first + GROUP, n);
            alignas(64) real_t part[DEEP][ROWS] = {};  // of a; zeros after its last row
            for (int from = 0; from < k; from += DEEP) {
                const int deep = std::min(DEEP, k - from);
                for (int i = 0; i < deep; i++) {
                    const real_t* at = a + row * a_row + (from + i) * a_k;
                    if (a_row == 1) std::copy_n(at, rows, part[i]);
                    else for (int r = 0; r < rows; r++) part[i][r] = at[r * a_row];
                }
                for (int column = first; column < last;) {
                    const real_t* at = b + column * b_column + from * b_k;
                    real_t* to = c + size_t(column) * ldc + row;
                    const int left = last - column, columns = left >= COLUMNS ? COLUMNS : left >= 4 ? 4 : 1;
                    (columns == COLUMNS ? tile<COLUMNS> : columns == 4 ? tile<4> : tile<1>)(
                        part, at, b_column, b_k, deep, to, ldc, rows, from ? 1 : keep);
                    column += columns;
                }
            }
        }, 1);
    }

  private:
    template <int N>  // columns
    static void tile(const real_t (*a)[ROWS], const real_t* b, size_t b_column, size_t b_k, int deep, real_t* c, int ldc,
                     int rows, real_t keep) {
        Vector sums[N][VECTORS] = {};
        for (int i = 0; i < deep; i++, b += b_k)
#pragma GCC unroll 16
            for (int j = 0; j < N; j++)
#pragma GCC unroll 4
                for (int v = 0; v < VECTORS; v++)
                    sums[j][v] += reinterpret_cast<const Vector*>(a[i])[v] * b[j * b_column];
        for (int j = 0; j < N; j++, c += ldc) {
            const real_t* sum = reinterpret_cast<const real_t*>(sums[j]);
            if (keep == 0) std::copy_n(sum, rows, c);  // c may start as anything
            else for (int r = 0; r < rows; r++) c[r] = sum[r] + keep * c[r];
        }
    }
};
#endif

// The training step on the GPU, and the statistics forward pass the weight average needs.
#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <map>
#include <string>
#include <vector>

#include "layout.h"

#define CHECK_CUDA(call) check_cuda(call, #call, __FILE__, __LINE__)
#define CHECK_BLAS(call) check_blas(call, #call, __FILE__, __LINE__)
void check_cuda(cudaError_t e, const char* what, const char* file, int line);
void check_blas(cublasStatus_t e, const char* what, const char* file, int line);

template <class T>
T* device(size_t n) {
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

// Positions a row each, on the device: a batch, or the replay buffer.
struct Positions {
    uint64_t *me, *opp, *legal;  // discs of the player to move, the other's, and legal squares
    uint8_t* pass;               // whether passing is legal
    float* policy;               // (n, ACTIONS) the search's visits as probabilities
    float* value;                // the game's result for the player to move
    static Positions allocate(size_t n);
};

struct Losses {
    float loss, policy, value, grad_norm;
};

enum class Type { bf16, f32 };  // what the convolutions compute in, as --train-dtype

// where the GPU's time goes, by kernel, between the two calls
void profile_start();
void profile_print();

class Trainer {
  public:
    // `batch` positions a step, taken `tile` at a time between normalizations: multiples of 4
    Trainer(int batch, Type type, int tile = 1024);

    // the state a step moves, on the device
    float *params, *mu, *nu;              // P::size each
    float *running_mean, *running_var;    // N::size each
    int64_t bn_steps = 0, adam_steps = 0;
    float lr = 1e-3f, weight_decay = 0.5f;

    // one step on `batch_positions`; its losses go to losses(slot)
    void step(int slot);
    Positions batch;
    // `batch` from rows of a buffer, each through its symmetry (0 to 7); arrays on the device
    void gather(const Positions& buffer, const int* rows, const uint8_t* symmetries);
    std::vector<Losses> read_losses(int n);  // slots 0 to n - 1; waits for the steps

    // each normalization's mean and variance over `n` batches together, through `weights`
    // (Trainer.average_norm_state): start, add the current batch n times, then finish
    void norm_start(const float* weights);
    void norm_add();
    void norm_finish(float* mean, float* var);  // N::size, on the device

    // for the tests
    float *grads;
    float *logits, *values;
    void forward_backward();

    int batch_size() const { return B; }
    static constexpr int SLOTS = 4096;
    static void set_symmetries();  // must run once in the process before gather

  private:
    template <class T> void forward(const float* weights, bool heads);
    template <class T> void backward();
    // boards of the batch taken at a time between two normalizations
    const int TILE;
    struct Tile {
        int board, boards, rows;  // the first board, and how many boards and squares
        size_t at;                // the first square
    };
    template <class F> void tiles(F each);
    float* part_of(const Tile& t, int channels) { return part + size_t(t.board) * 2 * channels; }
    template <class T> void gemm(cublasOperation_t a, cublasOperation_t b, int m, int n, int k,
                                 const T* A, int lda, const T* B, int ldb, T* C, int ldc);
    template <class T> void weight_grads(int in, int out, const Tile& t, const T* x, const T* g, float* grad);
    void sgemm(cublasOperation_t a, cublasOperation_t b, int m, int n, int k, const float* A, int lda,
               const float* B, int ldb, float* C, int ldc, float beta = 0);
    void start_forward(const float* weights);
    void norm_stats(int at, int channels);
    void norm_grads(int at, int channels, int blocks);
    void reduce(const float* part, int rows, int width, float* out);

    int B, S;  // positions, and squares: rows of the feature maps
    Type type;
    cublasHandle_t blas;
    const float* weights_ = nullptr;
    void *w;                         // the parameters in the compute type
    // whole maps: see forward, and hh the heads' convolution's output
    float *x[BLOCKS + 1];
    void *stem, *d[BLOCKS], *h[BLOCKS], *q[BLOCKS], *hh;
    float *gx, *g96;                 // gradients: the trunk's, the heads' convolution's output's
    void *g64, *g128;
    void *tile_a, *tile_b;           // a tile's
    float *shift, *mean, *rsq, *scale, *offset, *gmean, *gxmean, *var;  // N::size
    float *part, *tap_part;          // partial sums, a row a thread block
    float *part2, *sums, *reduced;   // sums of those
    float *ppool, *vpool, *pbias, *hid, *gppool, *gvpool, *gbias, *gpre, *gpass, *glogits, *gvalue;
    uint8_t *pties, *vties;
    float *losses;
    float *wf_mean, *wf_spread, *wf_var;
    int wf_n = 0;
};

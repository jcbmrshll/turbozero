// The -native.npz donnager's actors load: the network's normalizations folded into its weights,
// quantized on calibration boards (export_native.py's algorithm, for this one network).
#pragma once
#include <cstdint>
#include <vector>

#include "train.h"

class Exporter {
  public:
    explicit Exporter(int positions);  // the calibration's, 256 or more

    // the boards to calibrate on, `positions` of them: given, or rows of a buffer
    void set_boards(const std::vector<uint64_t>& me, const std::vector<uint64_t>& opp);
    void pick_boards(const Positions& buffer, const std::vector<int>& rows);
    // The file of a network's parameters and its normalizations' means and variances. Each
    // block's convolutions' alpha and clip are searched with `search`, else the last search's
    std::vector<uint8_t> run(const std::vector<float>& params, const std::vector<float>& mean,
                             const std::vector<float>& var, bool search);
    std::vector<int> choices;  // the last search's, indices into its grid

  private:
    struct Columns {  // of a map's channels
        std::vector<float> low, high, mean, nonzero;
    };
    struct Quantized {
        std::vector<float> q, scale, bias, inverse;
        float zero_point;
    };
    struct Layer {  // a 1x1 convolution, folded: 8 of the blocks', then the heads'
        int in, out;
        std::vector<float> w, b;
        std::vector<float> low, high, mean;  // its inputs' ranges, and its outputs' means
        float* samples = nullptr;            // its inputs on the search's boards
        Quantized quantized;
    };
    static Quantized quantize(const Layer& l, float clip, float alpha, float rest);
    int searched(const Layer& l);
    Columns columns(const float* x, int rows, int channels);
    void multiply(const std::vector<float>& w, int in, int out, int rows, const float* x, float* y);
    void affine(const float* x, int rows, int channels, const std::vector<float>& scale,
                const std::vector<float>& bias, bool relu, float* y);
    const float* upload(int slot, const std::vector<float>& v);
    template <class Conv> std::vector<float> forward(bool last, Conv conv);

    int n, S;
    uint64_t *me, *opp;
    int* picked;
    cublasHandle_t blas;
    std::vector<Layer> layers;
    std::vector<float> stem_w, stem_b, stem_scale, final_a, final_c, hidden_w, hidden_b, value_w, value_b;
    std::vector<float> scan_w[BLOCKS], dw_bias[BLOCKS];
    std::vector<float> x_absmax, scan_absmax, positive[BLOCKS];
    float *x, *y, *h, *u, *want, *part, *errors, *largest, *slots[4];
};

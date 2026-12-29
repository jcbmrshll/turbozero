// The network's forward pass written plainly, in double and on the host, for the tests.
#pragma once
#include <cmath>
#include <vector>

#include "../game.h"
#include "../layout.h"

struct Plain {
    using W = othello::Weights;
    using N = othello::Norms;
    using Map = std::vector<double>;  // (squares of all boards, channels)
    Map policy, value, mean = Map(N::size), var = Map(N::size);

    template <class Real>
    Plain(const std::vector<Real>& weights, const std::vector<Othello::Input>& inputs)
        : w(weights.begin(), weights.end()), boards(inputs.size()) {
        using namespace othello;
        const int squares = boards * 64;
        auto on = [](int r, int c) { return r >= 0 && r < 8 && c >= 0 && c < 8; };
        Map x(squares * C);
        for (int s = 0; s < squares; s++)
            for (int i = 0; i < 9; i++) {
                const int r = s % 64 / 8 + i / 3 - 1, c = s % 8 + i % 3 - 1;
                for (int plane = 0; on(r, c) && plane < 2; plane++)
                    if ((plane ? inputs[s / 64].opp : inputs[s / 64].me) >> (r * 8 + c) & 1)
                        for (int j = 0; j < C; j++) x[s * C + j] += w[W::stem + j * 18 + plane * 9 + i];
            }
        normalize(x, N::added(0), C);
        for (int block = 0; block < BLOCKS; block++) {
            Map y(squares * C);
            int t = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++)
                    for (int k = dy || dx ? 1 : 0; k <= (dy || dx ? 7 : 0); k++, t++)
                        for (int s = 0; s < squares; s++) {
                            const int r = s % 64 / 8 + k * dy, c = s % 8 + k * dx;
                            for (int j = 0; on(r, c) && j < C; j++)
                                y[s * C + j] += w[W::filter(block) + j * TAPS + t] * x[(s / 64 * 64 + r * 8 + c) * C + j];
                        }
            normalize(y, N::filter(block), C);
            y = linear(y, W::expand(block), H, C);
            normalize(y, N::expand(block), H);
            relu(y);
            y = linear(y, W::project(block), C, H);
            normalize(y, N::added(block + 1), C);
            for (size_t i = 0; i < x.size(); i++) x[i] += y[i];
        }
        normalize(x, N::last, C);
        relu(x);
        Map y = linear(x, W::heads, HEADS, C);
        normalize(y, N::heads, HEADS);

        Map pooled[2] = {Map(boards * POOLED), Map(boards * POOLED)};
        for (int s = 0; s < squares; s++)
            for (int j = 0; j < 2 * HEAD; j++) {
                double* p = &pooled[j / HEAD][s / 64 * POOLED + j % HEAD];
                const double v = fmax(y[s * HEADS + HEAD + j], 0);
                p[0] += v / 64, p[HEAD] = fmax(p[HEAD], v);
            }
        const Map bias = linear(pooled[0], W::pool_linear, HEAD, POOLED), pass = linear(pooled[0], W::pass_w, 1, POOLED);
        policy.resize(boards * 65);
        for (int s = 0; s < squares; s++)
            for (int j = 0; j < HEAD; j++)
                policy[s / 64 * 65 + s % 64] += fmax(y[s * HEADS + j] + bias[s / 64 * HEAD + j], 0) * w[W::square + j];
        for (int b = 0; b < boards; b++) policy[b * 65 + 64] = pass[b] + w[W::pass_b];
        Map hidden = linear(pooled[1], W::hidden_w, HIDDEN, POOLED);
        for (size_t i = 0; i < hidden.size(); i++) hidden[i] += w[W::hidden_b + i % HIDDEN];
        relu(hidden);
        value = linear(hidden, W::value_w, 1, HIDDEN);
        for (double& v : value) v += w[W::value_b];
    }

  private:
    Map w;
    int boards;

    static void relu(Map& x) {
        for (double& v : x) v = fmax(v, 0);
    }
    Map linear(const Map& x, int at, int outputs, int inputs) const {
        const int rows = x.size() / inputs;
        Map y(size_t(rows) * outputs);
        for (int r = 0; r < rows; r++)
            for (int i = 0; i < inputs; i++)
                if (const double v = x[r * inputs + i])
                    for (int o = 0; o < outputs; o++) y[r * outputs + o] += v * w[at + o * inputs + i];
        return y;
    }
    void normalize(Map& x, int at, int channels) {
        const int rows = x.size() / channels;
        for (int c = 0; c < channels; c++) {
            double sum = 0, square = 0;
            for (int r = 0; r < rows; r++) sum += x[r * channels + c];
            mean[at + c] = sum / rows;
            for (int r = 0; r < rows; r++) square += pow(x[r * channels + c] - sum / rows, 2);
            var[at + c] = square / rows;
            const double scale = w[W::norms + at + c] / sqrt(square / rows + 1e-5), offset = w[W::norms + N::size + at + c];
            for (int r = 0; r < rows; r++) x[r * channels + c] = (x[r * channels + c] - sum / rows) * scale + offset;
        }
    }
};

// precision: float64 bf16
// Unit, equivariance, and finite-difference gradient tests for Track 1 pattern-count (FEW/SUPER/0)
// and hybrid ray-scan + full 64x64 Multi-Head Self-Attention (ATTN_BLOCKS) variants:
//   1. Exact float64 finite-difference gradient checks on:
//      - NetHybridPatFew:     BLOCKS=2, ATTN_BLOCKS=1 (1 ray + 1 MHSA), C=16, H_ATTN=4, PAT_MODE=FEW (4 families)
//      - NetPureAttnPatSuper: BLOCKS=1, ATTN_BLOCKS=1 (pure MHSA), C=24, H_ATTN=4, GATED_MLP, PAT_MODE=SUPER (14 families)
//   2. D4 symmetry invariance of PairOrbits (528 orbits covering 64x64 pairs) + full-network D4 equivariance
//   3. bf16 forward/backward NaN/Inf smoke, Mode::TRAIN vs Mode::PLAY parity, CUDA graph replay, and .weights round-trip
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../../../core/checks.cuh"
#include "../../../core/files.h"
#include "../12x128/arch_variants.cuh"
#include "../12x128/margin.cuh"

using othello::PatMode;
using NetHybridPatFew = VariantRayNetwork<othello::ArchSpec<2, 16, 2, 1, 1, PatMode::FEW, false, false, 4, 6, 1, 4>>;
using NetPureAttnPatSuper =
    VariantRayNetwork<othello::ArchSpec<1, 24, 3, 2, 1, PatMode::SUPER, false, true, 4, 6, 1, 4>>;
using NetHybridNoPat = VariantRayNetwork<othello::ArchSpec<2, 16, 2, 1, 0, PatMode::BASE, false, false, 4, 6, 1, 4>>;

namespace {

template <class Net>
int check_summary_matches() {
    const auto s = Net::summary();
    const auto params = Net::params();
    return (s.total_params != size_of(params)) || (s.statistics != Net::STATISTICS) ||
           (s.trunk_params + s.pattern_params + s.head_params + s.norm_params != s.total_params) ||
           (s.ray_blocks + s.attn_blocks != s.blocks) || (s.total_macs <= 0);
}

void check_new_summaries(Report& report) {
    using namespace othello::variants;
    int bad = 0;
    bad += check_summary_matches<Net12x128NoPat>();
    bad += check_summary_matches<Net12x128Pat4>();
    bad += check_summary_matches<Net12x128Pat14>();
    bad += check_summary_matches<Net12x128_10r2a>();
    bad += check_summary_matches<Net12x128_8r4a>();
    bad += check_summary_matches<Net12x128_6r6a>();
    bad += check_summary_matches<Net12x128_12a>();
    report("summaries: param/MAC breakdown mismatches across 7 new configs", bad);
}

#if defined(PRECISION_FLOAT64)
void check_pair_orbits(Report& report) {
    const auto& P = othello::HOST_PAIR_ORBITS;
    int bad = (P.total != othello::PairOrbits::COUNT) + (P.total_pairs != 64 * 64);
    int seen[64][64] = {};
    for (int o = 0; o < othello::PairOrbits::COUNT; o++) {
        if (P.count[o] != 4 && P.count[o] != 8) bad++;
        for (int m = 0; m < P.count[o]; m++) {
            const int q = P.members_q[o][m], k = P.members_k[o][m];
            if (P.id[q][k] != o) bad++;
            seen[q][k]++;
        }
    }
    for (int i = 0; i < 64; i++) {
        for (int j = 0; j < 64; j++) {
            if (seen[i][j] != 1) bad++;
            const uint16_t oid = P.id[i][j];
            for (int sym = 0; sym < Othello::SYMMETRIES; sym++) {
                const int ti = Othello::turn_action(i, sym);
                const int tj = Othello::turn_action(j, sym);
                if (P.id[ti][tj] != oid) bad++;
            }
        }
    }
    report("pair orbits: D4 invariance or partition errors", bad);
}

// Verify that PatMode::FEW covers 56/64 squares and leaves orbit (2,3) cleanly at over=0,
// while PatMode::SUPER covers all 64 squares with 14 families / 206,550 rows.
void check_pattern_layouts(Report& report) {
    const auto& few = othello::HOST_PATTERNS_FEW;
    const auto& sup = othello::HOST_PATTERNS_SUPER;
    int zero_few = 0, zero_sup = 0;
    for (int sq = 0; sq < 64; sq++) {
        zero_few += (few.over[sq] == 0);
        zero_sup += (sup.over[sq] == 0);
    }
    const int bad = (zero_few != 8) + (zero_sup != 0) + (few.rows[4] != 39366) + (sup.rows[14] != 206550);
    report("pattern layouts: FEW/SUPER coverage or row-count errors", bad);
}

// Verify strict D4 symmetry equivariance of k_mhsa_fwd (with D4 PairOrbits bias)
void check_mhsa_d4_equivariance(Report& report) {
    Scope scope;
    constexpr int C = 16, H_ATTN = 4;
    Random random{31};
    std::vector<compute_t> qkv(Othello::SYMMETRIES * 64 * 3 * C);
    for (int sq = 0; sq < 64; sq++)
        for (int c = 0; c < 3 * C; c++) qkv[sq * 3 * C + c] = 2 * random.uniform() - 1;
    for (int k = 1; k < Othello::SYMMETRIES; k++) {
        for (int sq = 0; sq < 64; sq++) {
            const int tsq = Othello::turn_action(sq, k);
            for (int c = 0; c < 3 * C; c++) qkv[(k * 64 + tsq) * 3 * C + c] = qkv[sq * 3 * C + c];
        }
    }
    std::vector<real_t> bias(H_ATTN * othello::PairOrbits::COUNT);
    for (real_t& v : bias) v = 2 * random.uniform() - 1;

    auto* d_qkv = device<compute_t>(qkv.size());
    auto* d_bias = device<real_t>(bias.size());
    auto* d_ctx = device<compute_t>(Othello::SYMMETRIES * 64 * C);
    to_device(d_qkv, qkv.data(), qkv.size());
    to_device(d_bias, bias.data(), bias.size());
    const dim3 grid(Othello::SYMMETRIES, H_ATTN);
    LAUNCH(grid, 64, (othello::k_mhsa_fwd<C, H_ATTN>), d_qkv, d_bias, d_ctx);
    const std::vector<compute_t> ctx = to_host(d_ctx, Othello::SYMMETRIES * 64 * C);

    double max_err = 0;
    for (int k = 1; k < Othello::SYMMETRIES; k++) {
        for (int sq = 0; sq < 64; sq++) {
            const int tsq = Othello::turn_action(sq, k);
            for (int c = 0; c < C; c++) {
                const double a = double(ctx[(k * 64 + tsq) * C + c]);
                const double b = double(ctx[sq * C + c]);
                max_err = checks::worse(max_err, fabs(a - b));
            }
        }
    }
    report("k_mhsa_fwd: max D4 equivariance error", max_err, 1e-12);
}
#endif

#if !defined(PRECISION_FLOAT64)
template <class Net>
void check_bf16_smoke(Report& report, const char* tag) {
    Scope scope;
    constexpr int B = 4;
    Random random{29};
    checks::NetworkBench<Othello, Net, GameHeads> bench(B, random);
    const checks::Answer train = bench.answer(bench.net, Mode::TRAIN, B);
    const checks::Answer play = bench.answer(bench.net, Mode::PLAY, B, train.statistics);
    auto count_bad = [](const std::vector<real_t>& v) {
        int bad = 0;
        for (real_t x : v) bad += !std::isfinite(double(x));
        return bad;
    };
    const int nonfinite = count_bad(train.outputs) + count_bad(train.statistics) + count_bad(train.grads) +
                          count_bad(play.outputs);
    report(std::string(tag) + ": non-finite values in forward/backward", nonfinite);
    report(std::string(tag) + ": PLAY vs TRAIN outputs off by", checks::off_by(play.outputs, train.outputs),
           checks::NEAR);

    // .weights serialization round-trip
    const std::vector<Param> fparams = file_tensors(bench.params, Net::STATISTICS);
    std::vector<real_t> flat = bench.start;
    flat.insert(flat.end(), train.statistics.begin(), train.statistics.end());
    std::vector<Tensor> out_tensors, in_tensors;
    for (const Param& p : fparams) {
        Tensor t{p.name, p.shape, std::vector<float>(p.size())};
        for (int i = 0; i < p.size(); i++) t.values[i] = float(flat[p.offset + i]);
        out_tensors.push_back(std::move(t));
        in_tensors.push_back({p.name, p.shape, {}});
    }
    const char* tmpdir = std::getenv("TMPDIR");
    const std::string path = std::string(tmpdir && *tmpdir ? tmpdir : "build/tests") +
                             "/hybrid_attn_lut_test_" + tag + ".weights";
    write_weights(path, out_tensors);
    read_weights(path, in_tensors);
    std::remove(path.c_str());

    int mismatch = int(in_tensors.size() != out_tensors.size());
    for (size_t i = 0; i < std::min(in_tensors.size(), out_tensors.size()); i++) {
        if (in_tensors[i].name != out_tensors[i].name || in_tensors[i].shape != out_tensors[i].shape ||
            in_tensors[i].values != out_tensors[i].values)
            mismatch++;
    }
    report(std::string(tag) + ": .weights round-trip mismatches", mismatch);
}
#endif

}  // namespace

int main() {
    Report report;
    check_new_summaries(report);
#if defined(PRECISION_FLOAT64)
    check_pair_orbits(report);
    check_pattern_layouts(report);
    check_mhsa_d4_equivariance(report);
    { Scope s; check_gradients<Othello, NetHybridPatFew, GameHeads>(report, 4); }
    { Scope s; check_gradients<Othello, NetPureAttnPatSuper, GameHeads>(report, 5); }
#else
    check_names<NetHybridPatFew>(report);
    check_names<NetPureAttnPatSuper>(report);
    check_names<NetHybridNoPat>(report);
    check_bf16_smoke<NetHybridPatFew>(report, "hybrid_1r1a_pat4");
    check_bf16_smoke<NetPureAttnPatSuper>(report, "pure_attn_pat14");
    { Scope s; check_modes<Othello, NetHybridNoPat, GameHeads>(report); }
    { Scope s; check_recording<Othello, NetHybridNoPat, GameHeads>(report); }
#endif
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}

// precision: float64 bf16
// Unit and finite-difference gradient tests for Track 1 Othello architecture & stem variants:
//   1. Phase-conditioned pattern LUT (PAT_PHASES = 3), fractional expansion (expand = 1.5),
//      non-power-of-2 gate groups (C = 24), Gated MLP (ReLU-GLU), expanded head (Q = 8, P = 10)
//   2. Extended 11-family patterns + 8 explicit bitboard input planes (EXT_PATTERNS, EXTRA_PLANES)
//   3. Exact baseline parity with RayNetwork<othello::Rays<...>> and .weights serialization round-trip
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../../../core/checks.cuh"
#include "../../../core/files.h"
#include "../12x128/arch_variants.cuh"
#include "../12x128/margin.cuh"

// Two compact networks cover every new building block in float64 gradient checks:
//   NetPhaseGated: PAT_PHASES=3, C=24 (GROUP=3), expand=3/2 (H=36), GATED_MLP=true (E=72), Q=8, P=10
//   NetExtStem:    EXT_PATTERNS=true (11 families), EXTRA_PLANES=true (8 planes), C=16 (C==MIXED)
using NetPhaseGated = VariantRayNetwork<othello::ArchSpec<1, 24, 3, 2, 3, false, false, true, 8, 10>>;
using NetExtStem = VariantRayNetwork<othello::ArchSpec<1, 16, 2, 1, 1, true, true, false, 4, 6>>;
using NetTrunkRich = VariantRayNetwork<othello::ArchSpec<1, 24, 3, 2, 0, false, true, true, 8, 10>>;
using NetBaselineNoPat = VariantRayNetwork<othello::ArchSpec<1, 32, 2, 1, 0, false, false, false, 4, 6>>;
using RefBaselineNoPat = RayNetwork<othello::Rays<1, 32, false, true>>;
using NetBaselineSmall = VariantRayNetwork<othello::ArchSpec<1, 32, 2, 1, 1, false, false, false, 4, 6>>;
using RefBaselineSmall = RayNetwork<othello::Rays<1, 32, true, true>>;

namespace {

#if defined(PRECISION_FLOAT64)
// Check D4 symmetry equivariance of all 8 explicit bitboard planes on random positions
void check_extra_planes_equivariance(Report& report) {
    Random random{11};
    const std::vector<Sample<Othello>> samples = random_samples<Othello>(random, 16);
    int wrong = 0;
    for (const Sample<Othello>& s : samples) {
        uint64_t base[8];
        othello::build_stem_planes<true>(s.input, base);
        for (int sq = 0; sq < 64; sq++) {
            const bool legal_bit = (base[2] >> sq) & 1;
            const bool sample_bit = (s.legal[sq / 8] >> (sq % 8)) & 1;
            wrong += legal_bit != sample_bit;
        }
        for (int k = 0; k < Othello::SYMMETRIES; k++) {
            const Othello::Input turned = Othello::turn(s.input, k);
            uint64_t got[8];
            othello::build_stem_planes<true>(turned, got);
            for (int p = 0; p < 8; p++) {
                const uint64_t want = Othello::turn({base[p], 0}, k).me;
                wrong += got[p] != want;
            }
        }
    }
    report("extra planes: legal mismatch or D4 equivariance errors", wrong);
}

// Check phase interpolation weights across all disc counts
void check_phase_weights(Report& report) {
    int bad = 0;
    for (int discs = 4; discs <= 60; discs++) {
        const uint64_t mask = (1ULL << discs) - 1;
        int p0, p1;
        real_t w0, w1;
        othello::pattern_phase<3>({mask, 0}, p0, p1, w0, w1);
        if (p0 < 0 || p1 >= 3 || p1 != p0 + 1 || w0 < 0 || w1 < 0 || fabs(double(w0 + w1) - 1.0) > 1e-12) bad++;
    }
    report("phase LUT: invalid phase indices or weights", bad);
}

// Check exact baseline parity against RayNetwork<othello::Rays<...>>
template <class NetVar, class NetRef>
void check_parity_metadata(Report& report, const char* label) {
    const auto p_var = NetVar::params();
    const auto p_ref = NetRef::params();
    int meta_diff = (p_var.size() != p_ref.size()) + (NetVar::STATISTICS != NetRef::STATISTICS);
    for (size_t i = 0; i < std::min(p_var.size(), p_ref.size()); i++) {
        meta_diff += (p_var[i].name != p_ref[i].name) || (p_var[i].offset != p_ref[i].offset) ||
                     (p_var[i].shape != p_ref[i].shape) || (p_var[i].statistics != p_ref[i].statistics) ||
                     (p_var[i].frozen != p_ref[i].frozen);
    }
    report(std::string(label) + ": parameter/statistics metadata diffs", meta_diff);
}
#endif

#if !defined(PRECISION_FLOAT64)
template <class NetVar, class NetRef>
void check_parity_outputs(Report& report, const char* label, double tol) {
    Scope scope;
    Random r1{17};
    checks::NetworkBench<Othello, NetVar, GameHeads> b_var(16, r1);
    NetRef ref_net(16, Mode::TRAIN);
    const checks::Answer a_var = b_var.answer(b_var.net, Mode::TRAIN, 16);
    const checks::Answer a_ref = [&] {
        b_var.set_statistics({});
        ref_net.forward(Mode::TRAIN, b_var.weights, b_var.statistics, b_var.inputs, 16, b_var.outputs.host);
        b_var.run_heads(16);
        ref_net.backward(b_var.weights, b_var.inputs, 16, b_var.output_grads.host, b_var.grads);
        checks::Answer a;
        a.grads = to_host(b_var.grads, b_var.size);
        for (int h = 0; h < GameHeads::COUNT; h++) {
            const auto v = to_host(b_var.outputs.host[h], 16 * GameHeads::OUTPUTS[h]);
            a.outputs.insert(a.outputs.end(), v.begin(), v.end());
        }
        a.statistics = b_var.get_statistics();
        return a;
    }();
    report(std::string(label) + ": TRAIN outputs off by", checks::off_by(a_var.outputs, a_ref.outputs), tol);
    report(std::string(label) + ": TRAIN gradients off by", checks::off_by(a_var.grads, a_ref.grads), tol);
    const checks::Answer p_v = b_var.answer(b_var.net, Mode::PLAY, 16, a_var.statistics);
    b_var.set_statistics(a_ref.statistics);
    prepare(ref_net, b_var.weights);
    ref_net.forward(Mode::PLAY, b_var.weights, b_var.statistics, b_var.inputs, 16, b_var.outputs.host);
    std::vector<real_t> p_r_out;
    for (int h = 0; h < GameHeads::COUNT; h++) {
        const auto v = to_host(b_var.outputs.host[h], 16 * GameHeads::OUTPUTS[h]);
        p_r_out.insert(p_r_out.end(), v.begin(), v.end());
    }
    report(std::string(label) + ": PLAY outputs off by", checks::off_by(p_v.outputs, p_r_out), tol);
}
#endif

// Check summary consistency across all planned Track 1 screening configs
template <class Net>
int check_summary_matches() {
    const auto s = Net::summary();
    const auto params = Net::params();
    return (s.total_params != size_of(params)) || (s.statistics != Net::STATISTICS) ||
           (s.trunk_params + s.pattern_params + s.head_params + s.norm_params != s.total_params) || (s.total_macs <= 0);
}
void check_all_summaries(Report& report) {
    using namespace othello::variants;
    int bad = 0;
    bad += check_summary_matches<Baseline12x128>();
    bad += check_summary_matches<Net16x96>();
    bad += check_summary_matches<Net8x160>();
    bad += check_summary_matches<Net16x128>();
    bad += check_summary_matches<Net12x192>();
    bad += check_summary_matches<Net12x128Exp15>();
    bad += check_summary_matches<Net12x128Gated15>();
    bad += check_summary_matches<Net12x128Gated20>();
    bad += check_summary_matches<Net12x128RichHead>();
    bad += check_summary_matches<Net12x128Phase2>();
    bad += check_summary_matches<Net12x128Phase4>();
    bad += check_summary_matches<Net12x128ExtPat>();
    bad += check_summary_matches<Net12x128ExtraPlanes>();
    bad += check_summary_matches<Net12x128FullStem>();
    report("summaries: param/MAC breakdown mismatches across 14 configs", bad);
}

#if !defined(PRECISION_FLOAT64)
// Forward/backward NaN/Inf smoke + optional .weights round-trip check
template <class Net>
void check_smoke(Report& report, const char* tag, bool check_weights_io, bool check_phase_grads = false) {
    Scope scope;
    constexpr int COUNT = 16;
    Random random{23};
    checks::NetworkBench<Othello, Net, GameHeads> bench(COUNT, random);
    const checks::Answer train = bench.answer(bench.net, Mode::TRAIN, COUNT);
    const checks::Answer play = bench.answer(bench.net, Mode::PLAY, COUNT, train.statistics);
    auto count_bad = [](const std::vector<real_t>& v) {
        int bad = 0;
        for (real_t x : v) bad += !std::isfinite(double(x));
        return bad;
    };
    const int nonfinite = count_bad(train.outputs) + count_bad(train.statistics) + count_bad(train.grads) +
                          count_bad(play.outputs);
    report(std::string(tag) + ": non-finite values in forward/backward", nonfinite);

    if (check_phase_grads) {
        int empty_phases = 0;
        for (const Param& p : bench.params) {
            if (!p.name.ends_with(".table")) continue;
            const int per_phase = p.size() / Net::Spec::PAT_PHASES;
            for (int ph = 0; ph < Net::Spec::PAT_PHASES; ph++) {
                double norm2 = 0;
                for (int i = 0; i < per_phase; i++) {
                    const double g = double(train.grads[p.offset + ph * per_phase + i]);
                    norm2 += g * g;
                }
                if (!(norm2 > 0)) empty_phases++;
            }
        }
        report(std::string(tag) + ": (family, phase) slices with zero gradient", empty_phases);
    }

    if (!check_weights_io) return;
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
                             "/arch_variants_test_" + tag + ".weights";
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
    check_all_summaries(report);
#if defined(PRECISION_FLOAT64)
    check_extra_planes_equivariance(report);
    check_phase_weights(report);
    check_parity_metadata<othello::variants::Baseline12x128, RayNetwork<othello::Rays<12, 128, true, true>>>(
        report, "baseline 12x128 parity");

    { Scope s; check_gradients<Othello, NetPhaseGated, GameHeads>(report, 4); }
    { Scope s; check_gradients<Othello, NetExtStem, GameHeads>(report, 4); }
#else
    check_names<NetPhaseGated>(report);
    check_names<NetExtStem>(report);
    check_parity_outputs<NetBaselineNoPat, RefBaselineNoPat>(report, "baseline 1x32 bf16 parity", 1e-6);
    { Scope s; check_modes<Othello, NetTrunkRich, GameHeads>(report); }
    { Scope s; check_recording<Othello, NetTrunkRich, GameHeads>(report); }
    check_smoke<NetPhaseGated>(report, "bf16_phase_gated", true, true);
    check_smoke<NetExtStem>(report, "bf16_ext_stem", false, false);
#endif
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}

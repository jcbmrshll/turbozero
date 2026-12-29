// The training step against JAX's saved answers (reference.py's testdata/): the forward
// pass, the losses, every gradient, five steps in a row, and the statistics of the average.
// Each check prints how far off it is and its tolerance; the exit status is how many failed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

#include "export.h"
#include "host.h"
#include "io.h"
#include "train.h"

namespace {
int failed = 0;
using Arrays = std::map<std::string, Array>;

void report(const std::string& what, double off, double most) {
    const bool ok = off <= most;  // false for a NaN
    failed += !ok;
    printf("%-41s off by %.2e, at most %.0e%s\n", what.c_str(), off, most, ok ? "" : "   FAILED");
}

// |got - want| / |want|, as whole vectors
double relative(const float* got, const float* want, size_t n) {
    double off = 0, size = 0;
    for (size_t i = 0; i < n; i++) off += pow(double(got[i]) - want[i], 2), size += pow(double(want[i]), 2);
    return size > 0 ? sqrt(off / size) : sqrt(off);
}
double largest(const float* got, const float* want, size_t n) {
    double off = 0;
    for (size_t i = 0; i < n; i++) off = fmax(off, fabs(double(got[i]) - want[i]));
    return off;
}

void set_batch(Trainer& t, const Arrays& a, int i) {
    const int n = t.batch_size();
    to_device(t.batch.me, a.at("batch.me").as<uint64_t>() + i * n, n);
    to_device(t.batch.opp, a.at("batch.opp").as<uint64_t>() + i * n, n);
    to_device(t.batch.legal, a.at("batch.legal").as<uint64_t>() + i * n, n);
    to_device(t.batch.pass, a.at("batch.pass").as<uint8_t>() + i * n, n);
    to_device(t.batch.policy, a.at("batch.policy").f32() + size_t(i) * n * ACTIONS, size_t(n) * ACTIONS);
    to_device(t.batch.value, a.at("batch.value").f32() + i * n, n);
}

void start(Trainer& t, const Arrays& a) {
    to_device(t.params, a.at("start.params").f32(), P::size);
    to_device(t.mu, a.at("start.mu").f32(), P::size);
    to_device(t.nu, a.at("start.nu").f32(), P::size);
    to_device(t.running_mean, a.at("start.mean").f32(), N::size);
    to_device(t.running_var, a.at("start.var").f32(), N::size);
    t.bn_steps = t.adam_steps = *a.at("start.steps").as<int64_t>();
}

void check(const std::string& name, Type type, const Arrays& common, const Arrays& want, double rounding,
           int tile) {
    const int n = 64;
    Trainer t(n, type, tile);
    start(t, common);
    set_batch(t, common, 0);
    t.forward_backward();
    auto compare = [&](const char* what, const float* got, size_t size, const char* key, double most) {
        report(name + " " + what, relative(to_host(got, size).data(), want.at(key).f32(), size), most);
    };
    compare("logits", t.logits, size_t(n) * ACTIONS, "logits", rounding);
    compare("values", t.values, n, "values", rounding);
    compare("running means", t.running_mean, N::size, "mean", rounding);
    compare("running variances", t.running_var, N::size, "var", rounding);

    const std::vector<float> grads = to_host(t.grads, P::size);
    const float* wanted = want.at("grads").f32();
    const Tensor* all;
    const int count = tensors(&all);
    // each tensor's own, against its size or a thousandth of the whole gradient's: some offsets'
    // gradients are sums that nearly cancel, 5e-5 of the whole, and there JAX's own on the CPU
    // and on the GPU are 8e-5 of them apart
    double whole = 0, worst = 0;
    for (int i = 0; i < P::size; i++) whole += pow(double(wanted[i]), 2);
    std::string which;
    for (int i = 0; i < count; i++) {
        const Tensor& x = all[i];
        if (x.frozen) continue;
        double size = 0;
        for (int j = 0; j < x.size; j++) size += pow(double(wanted[x.offset + j]), 2);
        const double off = relative(&grads[x.offset], wanted + x.offset, x.size) *
                           fmin(1, sqrt(size / whole) * 1000);
        if (!(off <= worst)) worst = off, which = x.name;
    }
    report(name + " worst gradient, " + which, worst, 10 * rounding);
    report(name + " all gradients", relative(grads.data(), wanted, P::size), 3 * rounding);

    // five steps in a row, from the start again
    start(t, common);
    for (int i = 0; i < 5; i++) set_batch(t, common, i), t.step(i);
    const std::vector<Losses> losses = t.read_losses(5);
    const Losses first = losses[0];
    report(name + " losses", relative(&first.loss, want.at("loss").f32(), 3), rounding);
    report(name + " five steps' losses, norms", relative(&losses[0].loss, want.at("steps.losses").f32(), 20),
           3 * rounding);
    // how far the weights are from JAX's, against how far the steps moved them
    const std::vector<float> now = to_host(t.params, P::size);
    const float *then = common.at("start.params").f32(), *jax = want.at("steps.params").f32();
    double off = 0, moved = 0;
    for (int i = 0; i < P::size; i++) off += pow(now[i] - jax[i], 2), moved += pow(jax[i] - then[i], 2);
    report(name + " five steps' weights, of move", sqrt(off / moved), 30 * rounding);
    compare("five steps' variances", t.running_var, N::size, "steps.var", 3 * rounding);

    // the same five steps again give the same bits
    start(t, common);
    for (int i = 0; i < 5; i++) set_batch(t, common, i), t.step(i);
    report(name + " a second time", largest(to_host(t.params, P::size).data(), now.data(), P::size), 0);

    // the average's statistics, through other weights than the trainer's own
    start(t, common);
    float* weights = device<float>(P::size);
    to_device(weights, then, P::size);
    float *mean = device<float>(N::size), *var = device<float>(N::size);
    t.norm_start(weights);
    for (int i = 0; i < 5; i++) set_batch(t, common, i), t.norm_add();
    t.norm_finish(mean, var);
    compare("average's means", mean, N::size, "norm.mean", rounding);
    compare("average's variances", var, N::size, "norm.var", rounding);
}

// a batch gathered through each symmetry, against numpy's
void check_gather(const Arrays& common) {
    Trainer t(64, Type::f32);
    const int n = 64;
    Positions buffer = Positions::allocate(n);
    std::vector<int> rows(n);
    std::vector<uint8_t> symmetries(n);
    for (int i = 0; i < n; i++) rows[i] = (i * 37) % n, symmetries[i] = i % 8;
    const uint64_t *me = common.at("batch.me").as<uint64_t>(), *legal = common.at("batch.legal").as<uint64_t>();
    const float* policy = common.at("batch.policy").f32();
    to_device(buffer.me, me, n), to_device(buffer.legal, legal, n);
    to_device(buffer.opp, common.at("batch.opp").as<uint64_t>(), n);
    to_device(buffer.pass, common.at("batch.pass").as<uint8_t>(), n);
    to_device(buffer.policy, policy, size_t(n) * ACTIONS);
    to_device(buffer.value, common.at("batch.value").f32(), n);
    int* r = device<int>(n);
    uint8_t* s = device<uint8_t>(n);
    to_device(r, rows.data(), n), to_device(s, symmetries.data(), n);
    t.gather(buffer, r, s);
    const auto got_me = to_host(t.batch.me, n), got_legal = to_host(t.batch.legal, n);
    const auto got_policy = to_host(t.batch.policy, size_t(n) * ACTIONS);
    const int* symmetry = common.at("symmetry").as<int>();
    int wrong = 0;
    for (int i = 0; i < n; i++)
        for (int a = 0; a < ACTIONS; a++) {
            const int from = symmetry[symmetries[i] * ACTIONS + a];
            wrong += got_policy[i * ACTIONS + a] != policy[rows[i] * ACTIONS + from];
            if (a == 64) continue;
            wrong += (got_me[i] >> a & 1) != (me[rows[i]] >> from & 1);
            wrong += (got_legal[i] >> a & 1) != (legal[rows[i]] >> from & 1);
        }
    report("gathered squares wrong", wrong, 0);
}
// Puts block i's hidden channels in the order of their float offsets; returns where they were
std::vector<int> align(Arrays& a, int i) {
    const std::string b = "b" + std::to_string(i), q = "q." + std::to_string(i);
    std::vector<int> order(H);
    std::iota(order.begin(), order.end(), 0);
    const std::vector<float> by(a.at(b + ".expand.b").f32(), a.at(b + ".expand.b").f32() + H);
    std::sort(order.begin(), order.end(), [&](int x, int y) { return by[x] < by[y]; });
    // items a hidden channel each, together (an expand's outputs) or one to a row (a project's inputs)
    auto permute = [&](const std::string& name) {
        std::vector<uint8_t>& bytes = a.at(name).bytes;
        const std::vector<uint8_t> old = bytes;
        const bool inputs = name.find("project") != std::string::npos;
        const size_t item = inputs ? (name.ends_with(".q") ? 1 : 4) : old.size() / H;
        for (size_t j = 0; j < old.size() / item; j++)
            memcpy(&bytes[j * item], &old[(j / H * H + order[j % H]) * item], item);
    };
    for (const char* part : {".expand.w", ".expand.b", ".project.w"}) permute(b + part);
    for (const char* part : {".expand.q", ".expand.scale", ".expand.bias", ".project.q", ".project.inverse"})
        permute(q + part);
    return order;
}

// the export, against JAX's of the same weights and boards, array by array
void check_export(const Arrays& common, const std::string& dir, const std::string& out) {
    Arrays want = read_npz(dir + "/native.npz");
    const int n = common.at("calibration.me").size();
    auto host = [&](const char* name) {
        const Array& a = common.at(name);
        return std::vector<float>(a.f32(), a.f32() + a.size());
    };
    std::vector<float> mean = host("start.mean"), var = host("start.var");
    const float debias = 1 - pow(BN_MOMENTUM, *common.at("start.steps").as<int64_t>());
    for (int i = 0; i < N::size; i++) mean[i] /= debias, var[i] /= debias;
    Exporter exporter(n);
    const uint64_t *me = common.at("calibration.me").as<uint64_t>(), *opp = common.at("calibration.opp").as<uint64_t>();
    exporter.set_boards({me, me + n}, {opp, opp + n});
    const std::vector<uint8_t> file = exporter.run(host("start.params"), mean, var, true);
    write_atomic(out, file.data(), file.size());
    Arrays got = read_npz(out);
    // Hidden channels are in the order of how often they're active; a few pairs nearly tie, and
    // rounding decides. They're compared in the order of their offsets
    double moved = 0;
    for (int i = 0; i < BLOCKS; i++) {
        const std::vector<int> a = align(want, i), b = align(got, i);
        for (int j = 0; j < H; j++) moved += a[j] != b[j];
    }
    report("export's hidden channels elsewhere", moved / (BLOCKS * H), 0.05);
    report("export's arrays missing", want.size() - double(got.size()), 0);
    double worst = 0, whole = 0, steps = 0, wrong = 0;
    std::string which;
    for (const auto& [name, w] : want) {
        const auto it = got.find(name);
        if (it == got.end() || it->second.type != w.type || it->second.shape != w.shape) {
            printf("%s is missing, or of another type or shape\n", name.c_str());
            wrong++;
        } else if (w.type == "<f4") {
            const double off = relative(it->second.f32(), w.f32(), w.size());
            if (off > worst) worst = off, which = name;
        } else if (w.type == "|i1" || w.type == "<i2") {
            for (int64_t i = 0; i < w.size(); i++) {
                const int a = w.type == "|i1" ? it->second.as<int8_t>()[i] : it->second.as<int16_t>()[i];
                const int b = w.type == "|i1" ? w.as<int8_t>()[i] : w.as<int16_t>()[i];
                whole++, steps += a != b, wrong += abs(a - b) > 1;
            }
        } else {
            wrong += it->second.bytes != w.bytes;
        }
    }
    report("export's worst floats, " + which, worst, 1e-3);
    report("export's integers a step apart", steps / whole, 1e-3);
    report("export's other differences", wrong, 0);
}
// the weight average, initial weights, a shard, and the budget of steps
void check_host(const Arrays& common, const std::string& dir) {
    auto host = [&](const char* name) {
        const Array& a = common.at(name);
        return std::vector<float>(a.f32(), a.f32() + a.size());
    };
    std::vector<float> average = host("start.params");
    move_average(average, host("average.to"), 0.3f);
    report("the weight average", relative(average.data(), common.at("average").f32(), P::size), 1e-6);
    report("its share", fabs(average_share(5, 4) - 1 / 1.5) + fabs(average_share(100, 4) - 0.25), 1e-6);

    const Arrays want = read_npz(dir + "/shard.npz");
    const Shard shard = decode_shard("", read_file(dir + "/shard.tzs.zst"));
    const HostPositions p = unpack(shard.samples.data(), shard.samples.size());
    double wrong = p.me.size() != size_t(want.at("me").size());
    auto same = [&](const char* name, const auto& got) {
        const Array& w = want.at(name);
        wrong += w.bytes.size() != got.size() * sizeof got[0] || memcmp(w.bytes.data(), got.data(), w.bytes.size());
    };
    same("me", p.me), same("opp", p.opp), same("legal", p.legal), same("pass", p.pass);
    same("policy", p.policy), same("value", p.value);
    report("a shard's arrays that differ", wrong, 0);
    std::vector<uint8_t> torn = read_file(dir + "/shard.tzs.zst");
    torn.resize(torn.size() - 9);
    try {
        decode_shard("", torn);
        report("a torn shard read", 1, 0);
    } catch (const std::runtime_error&) {
    }

    Random random{0};
    const std::vector<float> initial = initial_params(random);
    const float most = *std::max_element(&initial[P::hidden_w], &initial[P::hidden_b]);
    report("initial weights' range", fabs(most - 0.125), 1e-3);
    report("initial scales", fabs(initial[P::stem_a] - 1) + fabs(initial[P::blocks + P::project_a]), 0);
    Sampler sampler{std::vector<uint32_t>(1000)};
    std::vector<int> rows(1000);
    sampler.sample(random, 1000, 1000, rows.data());
    std::sort(rows.begin(), rows.end());
    report("rows drawn twice", rows.end() - std::unique(rows.begin(), rows.end()), 0);
    Ratio ratio{8, 4096, 131072};
    ratio.ingested(300000);
    ratio.trained(256);
    report("credit past an epoch's kept", fabs(ratio.credit - 131072) + fabs(ratio.needed(256)), 0);
}
}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : "testdata";
    Trainer::set_symmetries();
    const Arrays common = read_npz(dir + "/common.npz");
    if (common.at("start.params").size() != P::size) {
        printf("the reference has %ld parameters, layout.h %d\n", long(common.at("start.params").size()), P::size);
        return 1;
    }
    check_gather(common);
    // the batch whole, and in tiles of which the last is short
    for (const int tile : {64, 24}) {
        const std::string in = tile < 64 ? ", tiles" : "";
        check("f32" + in, Type::f32, common, read_npz(dir + "/reference-f32.npz"), 1e-5, tile);
        check("bf16" + in, Type::bf16, common, read_npz(dir + "/reference-bf16.npz"), 1e-2, tile);
    }
    check_host(common, dir);
    check_export(common, dir, dir + "/../build/export.npz");
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed;
}

// precision: float64 bf16
// What a ray network's self-play training takes from the distillation: the margin's target, mixed with the search's
// value, and the auxiliary heads. Against the distillation's own code, by slopes, and in whole runs of a small network.
#include "../../../core/run.cuh"
#include "../12x128/auxiliary.cuh"
#include "../distill_targets.cuh"
#include "../endgame.h"
#include "12x128_known.cuh"

namespace fs = std::filesystem;
using Small = RayNetwork<othello::Rays<2, 32, false, true>>;  // no tables: they take most of the time
using Aux = othello::Auxiliary<Small>;
using Learner = Trainer<Othello, Small, GameHeads, Aux>;
using Bare = Trainer<Othello, Small, GameHeads>;

namespace {
constexpr bool DOUBLE = sizeof(real_t) == 8;

template <class T>
T* on_gpu(const std::vector<T>& v) {
    T* p = device<T>(v.size());
    to_device(p, v.data(), v.size());
    return p;
}
int empties(const Sample<Othello>& s) { return 64 - std::popcount(s.input.me | s.input.opp); }

// Positions whose search was off by some discs, but for every fifth, which doesn't know its value
std::vector<Sample<Othello>> searched(Random& random, int count) {
    std::vector<Sample<Othello>> samples = random_samples<Othello>(random, count);
    for (int n = 0; n < count; n++)
        if (n % 5) samples[n].search_value = std::clamp(samples[n].labels[0] + 40 * random.uniform() - 20, -64.f, 64.f);
    return samples;
}

// The margin's loss before it had options
__device__ real_t one_hot(const real_t* logits, const Sample<Othello>& s, real_t* grad) {
    constexpr int OUTPUTS = Margin::OUTPUTS;
    const int margin = (int(s.labels[0]) + 64) / 2;
    real_t most = logits[0], total = 0;
    for (int i = 1; i < OUTPUTS; i++) most = fmax(most, logits[i]);
    for (int i = 0; i < OUTPUTS; i++) total += exp(logits[i] - most);
    for (int i = 0; i < OUTPUTS; i++) grad[i] = exp(logits[i] - most) / total - (i == margin);
    return log(total) - (logits[margin] - most);
}
struct Answers {
    std::vector<real_t> targets, losses, grads;
};
__global__ void k_margin(const Sample<Othello>* samples, int count, const real_t* logits, Margin::Options options, bool old,
                         real_t* targets, real_t* losses, real_t* grads) {
    const int n = blockIdx.x * 64 + threadIdx.x;
    if (n >= count) return;
    const real_t* out = logits + n * Margin::OUTPUTS;
    real_t* grad = grads + n * Margin::OUTPUTS;
    targets[n] = Margin::target(samples[n], options);
    losses[n] = old ? one_hot(out, samples[n], grad) : Margin::loss(out, samples[n], options, grad);
}
Answers margin(const std::vector<Sample<Othello>>& samples, const std::vector<real_t>& logits, const Margin::Options& options,
               bool old = false) {
    Scope scope;
    const int count = samples.size();
    real_t *targets = device<real_t>(count), *losses = device<real_t>(count), *grads = device<real_t>(logits.size());
    LAUNCH(blocks_of(count, 64), 64, k_margin, on_gpu(samples), count, on_gpu(logits), options, old, targets, losses, grads);
    return {to_host(targets, count), to_host(losses, count), to_host(grads, logits.size())};
}

void check_margin_mix(Report& report) {
    using namespace othello::distill;
    constexpr int COUNT = 512;
    Random random{1};
    std::vector<Sample<Othello>> samples = searched(random, COUNT);
    for (int i = 0; i < 65; i++) samples[i].labels[0] = 2 * i - 64;  // every margin
    std::vector<real_t> logits(COUNT * Margin::OUTPUTS);
    for (real_t& v : logits) v = 8 * random.uniform() - 4;
    auto same = [](const Answers& a, const Answers& b) {
        return !memcmp(a.losses.data(), b.losses.data(), COUNT * sizeof(real_t)) &&
               !memcmp(a.grads.data(), b.grads.data(), a.grads.size() * sizeof(real_t));
    };
    const Answers plain = margin(samples, logits, {}, true);
    report("without a mix, its bits aren't those of one margin's loss", !same(plain, margin(samples, logits, {0, 20, 18})));
    std::vector<Sample<Othello>> unknown = samples;
    for (auto& s : unknown) s.search_value = NAN;
    report("nor without the search's values", !same(plain, margin(unknown, logits, {0.5f, 20, 18})));

    double off = 0;
    int mixed = 0, solved = 0;
    for (const Margin::Options o : {Margin::Options{0.5f, 20, 18}, {1, 1, 0}, {0.3f, 1000, 16}}) {
        const std::vector<real_t> got = margin(samples, logits, o).targets;
        ValueTargetConfig config;
        config.mode = ValueTargetMode::PHASE_DECAY, config.decay = PhaseDecaySchedule::EXP;
        config.alpha_max = o.q_mix_alpha, config.horizon = o.q_mix_horizon;
        for (int n = 0; n < COUNT; n++) {
            PositionRow row{};
            row.margin = samples[n].labels[0], row.search_value = samples[n].search_value;
            row.moves_to_outcome = std::max(0, empties(samples[n]) - o.solve_empties);
            off = checks::worse(off, fabs(got[n] - build_value_target(row, config)));
            mixed += got[n] != row.margin, solved += !row.moves_to_outcome && got[n] != row.margin;
        }
    }
    report("targets other than the distillation's, by", off, 1e-4);
    report("targets that are mixed, too few by", std::max(0, COUNT - mixed));
    report("of them for positions that are solved", solved);

    // by hand: 52 empty squares are 34 moves from a solve at 18
    Sample<Othello> s{};
    s.input = {0xfc0, 0x3f000}, s.labels[0] = 10, s.search_value = -6;
    report("the target at 52 empty squares, off by",
           fabs(margin({s}, std::vector<real_t>(65), {0.5f, 20, 18}).targets[0] - (10 - 16 * 0.5 * (1 - std::exp(-34 / 20.)))), 1e-5);
    Margin::Options options;
    options.know(OthelloEndgame{.solve_empties = 17});
    report("the endgame's setting isn't taken", options.solve_empties != 17);
    if (!DOUBLE) return;

    // positions don't meet, so output i of all is nudged at once
    const Margin::Options o{0.5f, 20, 18};
    const Answers middle = margin(samples, logits, o);
    double miss = 0, whole = 0;
    for (int i = 0; i < Margin::OUTPUTS; i++) {
        std::vector<real_t> losses[2];
        for (int up : {0, 1}) {
            std::vector<real_t> v = logits;
            for (int n = 0; n < COUNT; n++) v[n * Margin::OUTPUTS + i] += (up ? 1 : -1) * 1e-5;
            losses[up] = margin(samples, v, o).losses;
        }
        for (int n = 0; n < COUNT; n++) {
            const double slope = (losses[1][n] - losses[0][n]) / 2e-5;
            miss += pow(slope - middle.grads[n * Margin::OUTPUTS + i], 2), whole += slope * slope;
        }
    }
    report("the mixed loss's gradient, off its slope by", sqrt(miss / whole), 1e-7);
}

void check_aux_targets(Report& report) {
    using namespace othello::distill;
    constexpr int COUNT = 512;
    Random random{2};
    const std::vector<Sample<Othello>> samples = searched(random, COUNT);
    AuxTargets* targets = device<AuxTargets>(COUNT);
    LAUNCH(blocks_of(COUNT, 256), 256, othello::k_aux_targets, on_gpu(samples), COUNT, real_t(0.25), targets);
    const std::vector<AuxTargets> got = to_host(targets, COUNT);
    double off = 0;
    int wrong = 0, passes = 0;
    for (int n = 0; n < COUNT; n++) {
        const Sample<Othello>& s = samples[n];
        uint64_t legal;
        memcpy(&legal, s.legal, 8);
        const AuxTargets want = make_aux_target(legal, s.policy, 255, false, 0, 0, 0, int8_t(s.labels[0]), NAN, s.search_value, NAN,
                                                nullptr, nullptr, AuxConfig{});
        for (int a = 0; a < AUX_ACTIONS; a++) off = checks::worse(off, fabs(got[n].soft_policy[a] - want.soft_policy[a]));
        wrong += got[n].legal != want.legal || got[n].is_pass != want.is_pass || memcmp(&got[n].short_value, &s.search_value, 4);
        wrong += (got[n].margin > 0) != (want.margin > 0) || (got[n].margin < 0) != (want.margin < 0);
        passes += got[n].is_pass;
    }
    report("soft policies, off the distillation's by", off, 1e-6);
    report("other auxiliary targets that differ, or no pass among them", wrong + !passes);
}

constexpr int BATCH = 64;
TrainerSettings settings() { return {.batch = BATCH, .weight_decay = 0.01f, .head_weights = {1, 0.5f}}; }
void turn_on(Learner& t) {
    t.options = {{}, {{0.5f, 20, 18}}};
    t.auxiliary.options = {0.08f, 4, 0.05f, 0.03f, 0};
}
template <class T>
std::vector<real_t> state(const T& t) {
    std::vector<real_t> all;
    for (const real_t* a : {t.state.weights, t.state.mu, t.state.nu})
        for (real_t v : to_host(a, t.size)) all.push_back(v);
    return all;
}

void check_trainer(Report& report) {
    Random random{3};
    const std::vector<real_t> start = DOUBLE ? checks::wide_weights(Small::params(), random) : initial_weights(Small::params(), random);
    auto* batch = on_gpu(searched(random, BATCH));
    auto begin = [&]<class T>(T& t) { to_device(t.state.weights, start.data(), t.size); };
    {  // at 0 they change nothing, nor do they once they are turned off again
        Scope scope;
        Learner with(settings());
        Bare without(settings());
        begin(with), begin(without);
        for (int i = 0; i < 3; i++) with.step(batch, 1e-3f), without.step(batch, 1e-3f);
        report("with everything at 0, the weights have other bits", state(with) != state(without));
        report("or auxiliary heads are made", with.auxiliary.learned());
        with.auxiliary.options.wdl_weight = 0.03f, with.auxiliary.options.warmup_steps = 0;
        with.step(batch, 0), without.step(batch, 0);  // moves the averages of the gradients
        report("turned on, one of the heads changes nothing", state(with) == state(without));
        with.auxiliary.options.wdl_weight = 0, with.auxiliary.options.soft_weight = 0.08f;
        const std::vector<real_t> before = state(with);
        with.step(batch, 0), without.step(batch, 0);
        Metrics metrics;
        with.auxiliary.report(metrics);
        report("or another in its place", state(with) == before || !(metrics["aux_soft_policy_loss"] > 0) || metrics.count("aux_wdl_loss"));
        to_device(with.state.weights, to_host(without.state.weights, with.size).data(), with.size);
        to_device(with.state.mu, to_host(without.state.mu, with.size).data(), with.size);
        to_device(with.state.nu, to_host(without.state.nu, with.size).data(), with.size);
        to_device(with.state.running.mean, to_host(without.state.running.mean, Small::STATISTICS).data(), Small::STATISTICS);
        to_device(with.state.running.var, to_host(without.state.running.var, Small::STATISTICS).data(), Small::STATISTICS);
        with.state.steps = without.state.steps;
        with.auxiliary.options = {};
        for (int i = 0; i < 3; i++) with.step(batch, 1e-3f), without.step(batch, 1e-3f);
        report("turned off again, they still do", state(with) != state(without));
    }
    {  // a new head learns alone at first, each by its own steps
        Scope scope;
        Learner with(settings()), alone(settings());  // alone: no second head comes to it
        Bare without(settings());
        begin(with), begin(alone), begin(without);
        auto step = [&] { with.step(batch, 1e-3f), alone.step(batch, 1e-3f), without.step(batch, 1e-3f); };
        auto loss = [&](const char* name) {
            Metrics metrics;
            with.auxiliary.report(metrics);
            return metrics[name];
        };
        with.auxiliary.options = alone.auxiliary.options = {0, 4, 1, 0, 4, 0.003f};
        step();
        const double first = loss("aux_short_value_loss");
        step(), step();
        loss("aux_short_value_loss"), step();  // of the last step alone
        report("while the heads warm up, the network's weights have other bits", state(with) != state(without));
        report("or the heads don't learn", !(loss("aux_short_value_loss") < first));
        with.auxiliary.options.wdl_weight = 1;  // it would add to the same gradients
        step();
        report("after that they give no gradients", state(with) == state(without));
        report("or so does a new one beside them", state(with) != state(alone));
        to_device(with.state.mu, to_host(without.state.mu, with.size).data(), with.size);
        to_device(with.state.nu, to_host(without.state.nu, with.size).data(), with.size);
        to_device(with.state.weights, to_host(without.state.weights, with.size).data(), with.size);
        with.auxiliary.options.short_value_weight = 0;
        step(), step();
        report("nor does a later one warm up", state(with) != state(without));
        step(), step();
        report("or end to", state(with) == state(without));
    }
    {  // they learn
        Scope scope;
        Learner t(settings());
        begin(t), turn_on(t);
        Metrics first, last;
        t.step(batch, 1e-3f), t.auxiliary.report(first);
        for (int i = 0; i < 30; i++) t.step(batch, 2e-3f);
        t.auxiliary.report(last);
        for (int i = 0; i < 5; i++) t.step(batch, 1e-4f);
        t.auxiliary.report(last);
        // no policy's loss is under the entropy of what it learns
        auto* targets = device<othello::distill::AuxTargets>(BATCH);
        LAUNCH(1, trainer::THREADS, othello::k_aux_targets, batch, BATCH, real_t(0.25), targets);
        double entropy = 0;
        for (const auto& target : to_host(targets, BATCH))
            for (float p : target.soft_policy) entropy -= p > 0 ? p * log(p) / BATCH : 0;
        report("aux_soft_policy_loss over its least after 30 steps, of the first",
               (last["aux_soft_policy_loss"] - entropy) / (first["aux_soft_policy_loss"] - entropy), 0.9);
        report("the same of aux_short_value_loss", last["aux_short_value_loss"] / first["aux_short_value_loss"], 0.9);
        report("the same of aux_wdl_loss", last["aux_wdl_loss"] / first["aux_wdl_loss"], 0.9);
        report("the total isn't their sum by weight, by",
               fabs(last["aux_total_loss"] - 0.08 * last["aux_soft_policy_loss"] - 0.05 * last["aux_short_value_loss"] -
                    0.03 * last["aux_wdl_loss"]), 1e-7);
    }
    if (!DOUBLE) return;

    // All that the recipe learns, as one number, against its gradient for the network's weights. The first step's average
    // of the gradients is a tenth of them, and a learning rate of 0 leaves the weights
    Scope scope;
    Learner t(settings());
    turn_on(t);
    auto whole = [&](const std::vector<real_t>& weights) {
        to_device(t.state.weights, weights.data(), t.size);
        CHECK_CUDA(cudaMemset(t.state.mu, 0, t.size * sizeof(real_t)));
        t.step(batch, 0);
        const std::vector<double> numbers = t.read_reports();
        Metrics aux;
        t.auxiliary.report(aux);
        return numbers[0] + 0.5 * numbers[1] + aux["aux_total_loss"];
    };
    whole(start);
    std::vector<real_t> grads = to_host(t.state.mu, t.size);
    for (const char* name : {"stem.w", "b0.project.w", "pool_linear.w"}) {
        const std::vector<Param> params = Small::params();
        const auto p = std::find_if(params.begin(), params.end(), [&](const Param& p) { return p.name == name; });
        if (p == params.end()) { report(std::string("no tensor is ") + name, 1); continue; }
        double length = 0, slope[2];
        for (int i = p->offset; i < p->offset + p->size(); i++) length += pow(10 * grads[i], 2);
        for (int up : {0, 1}) {
            std::vector<real_t> w = start;
            for (int i = p->offset; i < p->offset + p->size(); i++) w[i] += (up ? 1e-6 : -1e-6) * 10 * grads[i] / sqrt(length);
            slope[up] = whole(w);
        }
        report(std::string("the whole recipe's gradient of ") + name + ", off its slope by",
               fabs((slope[1] - slope[0]) / 2e-6 / sqrt(length) - 1), 1e-4);
    }
}

// Random play in the place of self-play
struct Play {
    Play(const SelfPlaySettings& settings, const Starts<Othello>&, int, uint64_t seed) : settings(settings), random{seed} {}
    SelfPlaySettings settings;
    Starts<Othello> starts;
    ByTemperature choice;
    OthelloEndgame endgame;
    Metrics metrics;
    int epoch = 0;
    int64_t made = 0;
    std::vector<int> epochs;
    void set_network(const real_t*, Statistics) {}
    std::vector<Sample<Othello>> play(int positions) {
        metrics = {{"games_finished", positions}};
        return searched(random, positions);
    }
    template <class Pause>
    std::vector<Sample<Othello>> go_on(const Pause&) { return {}; }
    void keep(StateFile& file) { file("play", &random, 1); }
    bool keep_trees(StateFile&) { return true; }

  private:
    Random random;
};
int stop_in = 0;  // training steps until a signal
struct Stops : Aux {  // the same, and counts the steps
    using Aux::Aux;
    void step(float learning_rate, float decay) {
        Aux::step(learning_rate, decay);
        if (--stop_in == 0) raise(SIGTERM);
    }
};
int launch(const fs::path& dir, std::vector<std::string> flags) {
    Scope scope;
    flags.insert(flags.begin(), {"recipe", "--dir", dir});
    std::vector<char*> argv;
    for (std::string& f : flags) argv.push_back(f.data());
    RunSettings defaults;
    defaults.epochs = 2, defaults.positions = 128, defaults.passes = 2, defaults.buffer = 512, defaults.max_gpu_idle = 1;
    defaults.statistics_batches = 1, defaults.save_every = 1, defaults.trainer = settings();
    defaults.selfplay.full.value_scale = defaults.selfplay.fast.value_scale = 6;
    return run<Othello, Small, GameHeads, ByTemperature, OthelloEndgame, Play, void, Stops>(argv.size(), argv.data(), defaults);
}
std::string last_row(const fs::path& run) {
    std::istringstream in(read_file(run / "metrics.jsonl"));
    std::string row;
    for (std::string line; std::getline(in, line);) row = line;
    return row;
}
bool has(const std::string& text, const char* what) { return text.find(what) != std::string::npos; }

void check_runs(Report& report) {
    const fs::path root = fs::temp_directory_path() / ("selfplay_recipe_test." + std::to_string(getpid()));
    fs::create_directories(root);
    const std::vector<std::string> recipe = {"--margin-q-mix-alpha", "0.5", "--margin-q-mix-horizon", "20", "--aux-soft-weight", "0.08",
                                             "--aux-soft-temp", "4.0", "--aux-short-value-weight", "0.05", "--aux-wdl-weight", "0.03", "--aux-warmup-steps", "3"};
    auto with = [&](std::vector<std::string> flags) {
        flags.insert(flags.end(), recipe.begin(), recipe.end());
        return flags;
    };
    const fs::path bare = root / "bare", whole = root / "whole", halted = root / "halted", back = root / "back";
    report("a run without the heads fails", launch(bare, {}));
    report("it has them in its save or its metrics", has(read_file(bare / "state"), Aux::KEPT) + has(last_row(bare), "aux_"));

    // one that starts from it, and the same stopped inside an epoch
    report("one from its save with them fails", launch(whole, with({"--from", bare, "--epochs", "4"})));
    stop_in = 2;  // while they warm up
    report("or if it is stopped", launch(halted, with({"--from", bare, "--epochs", "4"})));
    report("it isn't stopped", !has(read_file(halted / "status"), "stopped"));
    stop_in = 0;
    report("or goes on", launch(halted, {}));
    const std::string name = "weights/000003.weights", weights = read_file(whole / name);
    report("it ends with other weights", weights != read_file(halted / name) || weights.empty());
    auto learned = [](const fs::path& run) {
        const std::string all = read_file(run / "state");
        const size_t at = all.find(Aux::KEPT);
        return at == std::string::npos ? "" : all.substr(at, 64 + 48 + 3 * (64 + sizeof(real_t) * 1000));
    };
    report("or other auxiliary heads", learned(whole) != learned(halted) || learned(whole).empty());
    for (const char* metric : {"aux_total_loss", "aux_soft_policy_loss", "aux_short_value_loss", "aux_wdl_loss"}) {
        const std::string row = last_row(whole), other = last_row(halted);
        const size_t at = row.find(metric), to = other.find(metric);
        report(std::string(metric) + " isn't in the metrics, or differs", at == row.npos || to == other.npos ||
               row.substr(at, row.find(',', at) - at) != other.substr(to, other.find(',', to) - to));
    }

    // the files of weights have the same tensors, which a network for play reads
    auto tensors = [](const fs::path& path) {
        const std::string all = read_file(path);
        return all.substr(0, all.find("\n\n"));
    };
    report("its weights have other tensors", tensors(whole / name) != tensors(bare / "weights/000001.weights"));
    from_tensors(read_weights(whole / name), name, file_tensors(Small::params(), Small::STATISTICS));

    // from a save with them, without them: what they learned stays, but nothing of it is used
    report("a run from that without them fails", launch(back, {"--from", whole, "--epochs", "5", "--aux-soft-weight", "0",
                                                               "--aux-short-value-weight", "0", "--aux-wdl-weight", "0"}));
    report("it has their metrics", has(last_row(back), "aux_"));
    fs::remove_all(root);
}
}  // namespace

int main() {
    Report report;
    check_margin_mix(report);
    check_aux_targets(report);
    check_trainer(report);
    check_runs(report);
    if (report.failures.empty()) puts("all checks passed");
    else printf("%zu checks FAILED\n", report.failures.size());
    return !report.failures.empty();
}

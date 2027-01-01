// A training run of the toy, through its command line: it learns, `live` changes it, and one that
// is stopped and resumed ends with the very bytes of one that isn't.
#include "../gpu.h"
#include "../real.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>

// The test looks on as each training step launches the optimizer: the launch with these arguments
enum class Decay : uint8_t;
namespace {
void launches_step(real_t*, real_t*, real_t*, const real_t* grads, const Decay*, int, float learning_rate, float, float,
                   double, double, void*);
void launches_step(...) {}  // any other
}  // namespace
#undef LAUNCH
#ifdef __CUDACC__
#define LAUNCH(blocks, threads, kernel, ...)                                       \
    do {                                                                           \
        launches_step(__VA_ARGS__);                                                \
        kernel<<<(blocks), (threads), 0, stream()>>>(__VA_ARGS__);                 \
        CHECK_CUDA(cudaPeekAtLastError());                                         \
    } while (0)
#else
#define LAUNCH(blocks, threads, kernel, ...) \
    (launches_step(__VA_ARGS__), launch(blocks, threads, [](auto... args) { kernel(args...); }, __VA_ARGS__))
#endif

#include "../checks.cuh"
#include "../run.cuh"
#include "toy/random_play.cuh"

namespace fs = std::filesystem;

namespace {
int failed = 0;
void report(const char* what, double off, double most) {
    const bool ok = off <= most;  // false for a NaN
    failed += !ok;
    printf("%-60s %.2e, at most %.0e%s\n", what, off, most, ok ? "" : "   FAILED");
}

int plays;        // calls of play
int stop_in = 0;  // training steps until a signal
int unweighed;    // steps whose length head had another weight than `live` gave it: none from epoch 3
int unhurried;    // steps by another learning rate than its
std::map<int, std::vector<double>> norms;  // of the steps' gradients, by the calls of play before
void launches_step(real_t*, real_t*, real_t*, const real_t* grads, const Decay*, int, float learning_rate, float, float,
                   double, double, void*) {
    double square = 0;
    for (real_t g : to_host(grads, nim::SIZE)) square += double(g) * g;
    norms[plays].push_back(sqrt(square));
    bool none = true;  // of the gradients of the length's own weights
    for (real_t g : to_host(grads + nim::W2 + 7 * nim::HIDDEN, nim::HIDDEN)) none &= g == 0;
    unweighed += none != (plays > 3);
    unhurried += learning_rate != (plays > 3 ? 0.003f : 0.02f);
    if (--stop_in == 0) raise(SIGTERM);
}
struct Network : GameNetwork {
    static inline int tile = 64, made_with = 0;
    static std::vector<Size> sizes() { return {{"tile", &tile, {16, 32, 64, 128}}}; }
    Network(int batch, Mode mode) : GameNetwork(batch, mode) { made_with = tile; }
    // a hidden unit starts afresh
    void between_epochs(const TrainerState& state, int epoch, Random& random, Metrics& metrics) {
        const int unit = random.below(nim::HIDDEN);
        std::vector<real_t> in(nim::INPUTS), zeros(nim::INPUTS);
        for (real_t& w : in) w = 1.4f * random.uniform() - 0.7f;
        const int at = nim::W1 + unit * nim::INPUTS;
        to_device(state.weights + at, in.data(), in.size());
        for (real_t* moment : {state.mu, state.nu}) to_device(moment + at, zeros.data(), zeros.size());
        metrics["tended"] = epoch, metrics["fresh_weight"] = in[0];
    }
};

std::map<int, double> tile_speeds;  // made up, 100 for the others
int timings;
struct MadeUp {
    double operator()(const std::string& name, const RunSettings&, double) {
        timings++;
        return name == "tile" && tile_speeds.count(Network::tile) ? tile_speeds[Network::tile] : 100;
    }
};

int foreign;                  // networks played with or measured that weren't the newest published
std::string newest;           // the .weights file expected, if any
fs::path directory;           // of the run
Metrics likeness;             // what the last positions made are like, by the network self-play was given
std::function<void(const RandomPlay&)> on_play;

void check_network(const real_t* weights, Statistics statistics) {
    bool own = false;  // the run has published
    for (const auto& file : fs::directory_iterator(directory / "weights"))
        if (!own || file.path() > newest) newest = file.path(), own = true;
    std::vector<real_t> mean(GameNetwork::STATISTICS, 0), var(GameNetwork::STATISTICS, 1), all;
    const std::vector<real_t> got = to_host(weights, nim::SIZE);
    if (newest.empty()) {
        foreign += to_host(statistics.mean, mean.size()) != mean || to_host(statistics.var, var.size()) != var;
        return;
    }
    for (const Tensor& t : read_weights(newest)) all.insert(all.end(), t.values.begin(), t.values.end());
    std::vector<real_t> want = got;
    for (real_t v : to_host(statistics.mean, mean.size())) want.push_back(v);
    for (real_t v : to_host(statistics.var, var.size())) want.push_back(v);
    foreign += all != want;
}
struct Play : RandomPlay {
    using RandomPlay::RandomPlay;
    const real_t* weights;
    Statistics statistics;
    void set_network(const real_t* weights, Statistics statistics) {
        check_network(weights, statistics);
        this->weights = weights, this->statistics = statistics;
    }
    std::vector<Sample<Nim>> play(int positions) {
        if (on_play) on_play(*this);
        plays++;
        std::vector<Sample<Nim>> made = RandomPlay::play(positions);
        for (Sample<Nim>& s : made)  // policies of more than one move, which have an entropy
            for (int a = 0; a < Nim::ACTIONS; a++)
                if (s.is_legal(a)) s.policy[a] = 0.9f * s.policy[a] + 0.1f / std::popcount(unsigned(s.legal[0]));
        static DataMetrics<Nim, GameNetwork, GameHeads> measure;
        likeness.clear(), measure(made, weights, statistics, {}, likeness);
        return made;
    }
};

RunSettings defaults() {
    RunSettings s;
    s.epochs = 6, s.positions = 512, s.passes = 4, s.buffer = 1500, s.learning_rate = 0.02f, s.save_every = 2;
    s.max_gpu_idle = 1, s.statistics_batches = 4, s.trainer.batch = 128, s.trainer.weight_decay = 0.01f;
    return s;
}
int launch(const fs::path& dir, std::vector<std::string> flags = {}, const std::string& from = "") {
    directory = dir, newest = from;  // the .weights file of the run it starts from
    flags.insert(flags.begin(), {"run_test", "--dir", dir});
    std::vector<char*> argv;
    for (std::string& f : flags) argv.push_back(f.data());
    auto own = [calls = 0](const EpochEnd<Nim>& end, Metrics& metrics) mutable {
        check_network(end.weights, end.statistics);
        foreign += newest.find(std::to_string(end.epoch) + ".weights") == std::string::npos;
        metrics["calls"] = ++calls;
        for (const auto& s : end.made) metrics["moves_left"] += s.labels[0];
        for (const auto& [name, value] : likeness) metrics["want_" + name] = value;
    };
    Network::tile = 64;  // as when a program starts
    return run<Game, Network, GameHeads, ByTemperature, NoEndgame, Play, MadeUp>(argv.size(), argv.data(), defaults(), own,
                                                                      ByTemperature{.halflife = 3});
}

std::vector<std::string> lines(const fs::path& path) {
    std::vector<std::string> all;
    std::istringstream in(read_file(path));
    for (std::string line; std::getline(in, line);) all.push_back(line);
    return all;
}
double field(const std::string& row, const std::string& name) {
    const size_t at = row.find("\"" + name + "\": ");
    return at == std::string::npos ? NAN : atof(&row[at + name.size() + 4]);
}
struct Points {  // a value in other units
    static constexpr const char* NAME = "points";
    static constexpr int OUTPUTS = 1;
    HD static real_t value(const real_t* out) { return *out; }
    static float outcome(const Nim::State& end, int player) { return 5 * Nim::result(end, player); }
    static constexpr float MOST = 5;
};
// what is chosen for a size of 64 by default, of 16, 32, 64 and 128, by their speeds, one list a round
int chosen(const std::vector<std::map<int, double>>& rounds, const std::set<std::string>& given = {}) {
    RunSettings s = defaults();
    int tile = 64;
    s.sizes = {{"tile", &tile, {16, 32, 64, 128}}};
    std::map<int, int> times;
    choose_sizes(s, given, [&](const std::string& name, const RunSettings&, double) {
        if (name != "tile") return 1.;
        const auto& speeds = rounds[std::min<size_t>(times[tile]++, rounds.size() - 1)];
        return speeds.count(tile) ? speeds.at(tile) : 100;
    });
    return s.sizes[0].value == tile ? tile : -1;
}
void check_choice() {
    report("a size 1.9% faster than the default is taken", chosen({{{32, 101.9}}}) != 64, 0);
    report("one 2.1% faster isn't", chosen({{{32, 102.1}}}) != 32, 0);
    report("nor the fastest of three", chosen({{{16, 103}, {32, 110}, {128, 105}}}) != 32, 0);
    report("one that is faster only once is taken", chosen({{{32, 110}}, {{32, 101}}}) != 64, 0);
    report("a given size is timed or changed", chosen({{{32, 110}}}, {"tile"}) != 64, 0);

    // batches: only those that make other groups of the 1024 games, two at least
    auto batches = [](double speed_of_256) {
        RunSettings s;
        s.selfplay.games = 1024;
        std::vector<int> tried;
        choose_sizes(s, {}, [&](const std::string&, const RunSettings& s, double) {
            tried.push_back(s.selfplay.play_batch);
            return s.selfplay.play_batch == 256 ? speed_of_256 : 100;
        });
        return std::pair{s.selfplay.play_batch, tried};
    };
    report("batches tried, other than 1024, 256 and 384", batches(109).second != std::vector{1024, 256, 384}, 0);
    report("a batch 9% faster is taken, or one 11% faster isn't", batches(109).first != 1024 || batches(111).first != 256, 0);
}
// a new run chooses and one that resumes keeps that, whatever is faster by then
void check_sizes(const fs::path& root) {
    const fs::path run = root / "sized", next = root / "next";
    auto start = [&](const fs::path& dir, std::map<int, double> speeds, std::vector<std::string> flags, int want,
                     bool times, const std::string& from = "") {
        tile_speeds = speeds, timings = 0;
        const bool fine = !launch(dir, flags, from) && Network::made_with == want && (timings > 0) == times;
        tile_speeds.clear();
        return !fine || read_file(dir / "config.json").find("\"tile\": " + std::to_string(want)) == std::string::npos;
    };
    report("a new run goes by another size than the fastest", start(run, {{32, 120}}, {"--epochs", "1"}, 32, true), 0);
    report("resumed, it chooses again", start(run, {{128, 120}}, {}, 32, false), 0);
    report("or stays with it if another is given", launch(run, {"--tile", "16"}) || Network::made_with != 16, 0);
    const std::string last = run / "weights/000000.weights";
    report("a run from it keeps its size", start(next, {{128, 120}}, {"--from", run, "--epochs", "2"}, 128, true, last), 0);
    report("a given size isn't taken as it is",
           start(root / "given", {{32, 120}}, {"--epochs", "1", "--tile", "16", "--play-batch", "512"}, 16, false), 0);
}
// A stopped run goes on by other settings, and another one starts by those it has by then
void check_changes(const fs::path& root) {
    const fs::path run = root / "changed", live = run / "live", part = run / "state.part";
    auto row = [&](size_t epoch, const fs::path& run) {
        const std::vector<std::string> rows = lines(run / "metrics.jsonl");
        return epoch < rows.size() ? rows[epoch] : "";
    };
    auto rate = [&](int epoch) { return float(field(row(epoch, run), "learning_rate")); };
    auto passes = [&](int epoch) { return round(field(row(epoch, run), "positions_trained") / field(row(epoch, run), "positions_made")); };
    fs::create_directories(run);
    replace_file(live, "learning_rate 0.003\n");
    int wrong = launch(run, {"--epochs", "1", "--learning-rate", "0.01"});
    wrong += launch(run, {"--epochs", "2", "--learning-rate", "0.01"});
    report("a flag given again undoes what `live` changed", wrong + (rate(0) != 0.003f) + (rate(1) != 0.003f), 0);
    wrong = launch(run, {"--epochs", "3", "--learning-rate", "0.005", "--positions", "256", "--batch", "64", "--buffer", "600",
                         "--momentum", "0.8", "--statistics-batches", "2", "--save-every", "1"});
    report("a new one doesn't win over `live`, or not all change", wrong + (rate(2) != 0.005f) +
           (field(row(2, run), "buffer_samples") != 600) + !(field(row(2, run), "positions_made") < 400), 0);
    std::vector<std::string> changes = lines(run / "changes.jsonl");
    report("the change isn't recorded", changes.size() != 3 || field(changes[2], "step") != 2 || field(changes[2], "batch") != 64 ||
           field(changes[2], "learning_rate") != 0.005 || field(changes[2], "buffer") != 600, 0);
    replace_file(live, "learning_rate 0.003\npasses 2\n");
    wrong = launch(run, {"--epochs", "4"}) + (rate(3) != 0.005f) + (passes(3) != 2);
    replace_file(live, "learning_rate 0.003\npasses 2\nlearning_rate 0.003\n");
    report("an old line of `live` wins over the flag, or a new one doesn't", wrong + launch(run, {"--epochs", "5"}) + (rate(4) != 0.003f), 0);

    // it crashes after the change is recorded and before a save has it
    auto crash = [&] {
        fs::create_directories(part / "in the way");
        const bool crashed = launch(run, {"--epochs", "6", "--passes", "5"}) == 1 && lines(run / "changes.jsonl").size() == 8;
        fs::remove_all(part);
        return crashed;
    };
    wrong = !crash() + launch(run, {"--epochs", "6"}) + (passes(5) != 2);
    changes = lines(run / "changes.jsonl");
    report("a change that crashed is half there without its flag", wrong + (changes.size() != 8) + !std::isnan(field(changes.back(), "passes")), 0);
    fs::create_directories(part / "in the way");
    wrong = launch(run, {"--epochs", "7", "--passes", "5"}) != 1;
    fs::remove_all(part);
    wrong += launch(run, {"--epochs", "7", "--passes", "5"}) + (passes(6) != 5);
    changes = lines(run / "changes.jsonl");
    report("or not there once with it", wrong + (changes.size() != 9) + (field(changes.back(), "passes") != 5), 0);
    wrong = !launch(run, {"--seed", "3"}) + !launch(run, {"--from", root / "whole"}) + launch(run, {"--seed", "0"});
    report("the seed or the source can change, or the same is refused", wrong, 0);

    // a program that has another name for one of its settings
    const fs::path source = root / "renamed", next = root / "by its settings";
    fs::create_directories(source);
    std::string state = read_file(run / "state");
    state[state.find("\nmomentum", state.find("the settings, ")) + 1] = 'M', replace_file(source / "state", state);
    wrong = launch(next, {"--from", source, "--epochs", "8", "--passes", "3"}, run / "weights/000006.weights");
    const std::string config = read_file(next / "config.json");
    for (const char* line : {"\"learning_rate\": 0.003,", "\"batch\": 64,", "\"buffer\": 600,", "\"passes\": 3,", "\"momentum\": 0.9,", "\"epochs\": 8,"})
        wrong += config.find(line) == std::string::npos;
    report("settings that aren't the source's with the flags on top", wrong, 0);
    const std::string from = read_file(next / "from.json"), want = "{\"from\": \"" + source.string() + "\", \"epochs\": 7,\n"
        " \"changed\": {\"epochs\": [7, 8], \"passes\": [5, 3]},\n \"unknown\": {\"Momentum\": \"0.8\"}}\n";
    report("from.json doesn't say what differs", from != want, 0);
    if (from != want) printf("%s%s", from.c_str(), want.c_str());

    // it crashes once a save has the change; and `live` is refused for one line, which is then put right
    on_play = [](const RandomPlay&) { throw std::runtime_error("made to crash"); };
    wrong = launch(run, {"--epochs", "9", "--momentum", "0.7"}) != 1;
    replace_file(live, "learning_rate 2\npasses 4\n");
    on_play = [&](const RandomPlay&) { replace_file(live, "learning_rate 0.001\npasses 4\n"); };
    wrong += launch(run) + (lines(run / "changes.jsonl").size() != 11);
    on_play = nullptr;
    report("a change is lost in a crash after its save", wrong || field(lines(run / "changes.jsonl")[9], "momentum") != 0.7, 0);
    report("the lines beside a refused one are lost", (passes(7) != 5) + (passes(8) != 4) + (rate(8) != 0.001f), 0);
}
// Without its search trees, or with those of another save, a run goes on, but not as the same games
void check_trees(const fs::path& root) {
    const fs::path run = root / "trees", bare = root / "bare", old = root / "old";
    int wrong = launch(run, {"--epochs", "1"});
    const std::string first = read_file(run / "trees");
    wrong += launch(run, {"--epochs", "2"});
    for (const fs::path& to : {bare, old}) fs::copy(run, to, fs::copy_options::recursive);
    fs::remove(bare / "trees"), replace_file(old / "trees", first);
    std::vector<std::string> made;
    for (const fs::path& each : {run, bare, old}) {
        wrong += launch(each, {"--epochs", "4"}, run / "weights/000001.weights");
        made.push_back(read_file(each / "weights/000003.weights"));
    }
    report("runs without the trees of their save fail", wrong || first.empty(), 0);
    report("or take those of another", made[1] != made[2] || made[0] == made[1] || made[0].empty(), 0);
}
// Every second save stays, and a run can start from it
void check_kept(const fs::path& root) {
    const fs::path run = root / "kept", second = run / "states/000002", next = root / "from kept";
    std::string before;
    on_play = [&](const RandomPlay&) {
        if (before.empty() && fs::exists(second)) before = read_file(second / "state"), stop_in = 3;
    };
    int wrong = launch(run, {"--epochs", "4", "--keep-every", "2", "--save-every", "3"});
    on_play = nullptr;
    wrong += before.empty() || before == read_file(run / "state") || before != read_file(second / "state");
    report("a save from inside an epoch takes the place of a kept one", wrong, 0);
    wrong = launch(run) + (std::distance(fs::directory_iterator(run / "states"), fs::directory_iterator()) != 2);
    wrong += read_file(run / "states/000004/state") != read_file(run / "state") || before != read_file(second / "state");
    report("saves kept, other than after 2 and 4 epochs", wrong, 0);
    wrong = std::distance(fs::directory_iterator(second), fs::directory_iterator()) != 1 || !fs::exists(run / "trees");
    report("a kept one has its search trees too, or the newest doesn't", wrong, 0);
    const std::string fourth = read_file(run / "states/000004/state");
    wrong = launch(run, {"--buffer", "300"}) + (read_file(run / "state").size() >= fourth.size());
    report("other settings change a kept save", wrong + (read_file(run / "states/000004/state") != fourth), 0);
    wrong = launch(next, {"--from", second, "--epochs", "3"}, run / "weights/000001.weights");
    report("a run from a kept save doesn't go on from there, or keeps it too", wrong || fs::exists(next / "states") || field(read_file(next / "metrics.jsonl"), "step") != 2, 0);
}
// The watch over a GPU that has nothing to do, by itself
void check_idle() {
    IdleWatch watch;
    int epoch = 0;
    bool awaited = false;
    // an epoch of 10 s in which the GPU stood still for `idle`, most of it because of `why`
    auto after = [&](double idle, const char* why = "leaf_wait_seconds", double own = 0, double needed = 8.7) {
        watch.begin(epoch++, awaited);
        watch.look("gpu-1", {{"seconds", 10}, {"gpu_busy_seconds", 10 - idle}, {why, 0.9 * idle}, {"cpus", 8}, {"cores_needed", needed}}, 0.1, own);
        return watch.starved("gpu-1");
    };
    auto says = [&](const char* text) { return watch.warnings.find(text) != std::string::npos; };
    report("the first epoch counts, or is warned of", after(9) + says("WARNING"), 0);
    report("4% idle are warned of", after(0.4) + says("WARNING"), 0);
    report("6% aren't, or count", after(0.6) + !says("WARNING: gpu-1's GPU had nothing to do for 6.0% of epoch 2: "), 0);
    report("one bad epoch between good ones, or two, end the run",
           after(2) != 1 || after(0) != 0 || after(2) != 1 || after(2) != 2 || after(0) != 0 || !watch.verdict.empty(), 0);
    awaited = true;
    report("epochs count while machines are awaited, or aren't warned of", after(2) + after(2) + after(2) + !says("20.0%"), 0);
    awaited = false;
    after(2), after(2);
    report("the third ends the run though the machine's own limit is higher", after(2, "", 1) != 3 || !watch.verdict.empty(), 0);
    report("the next doesn't without that", after(2) != 4 || !watch.verdict.starts_with("for 4 epochs in a row over max_gpu_idle, 0.1. gpu-1's GPU"), 0);
    int wrong = 0;
    for (auto [why, text] : {std::pair{"leaf_wait_seconds", "leaves to be solved. Too few cores: give it 9 cores, it has 8"},
                             {"solve_wait_seconds", "outcomes of games that had ended. Too few cores: give it 9 cores"},
                             {"outside_seconds", "files, metrics and saves. Give it longer epochs"},
                             {"", "the searches couldn't keep up. Too few cores: give it 9 cores"},
                             {"has_players", "it played too, as games came too slowly, and the searches couldn't keep up. Too few cores: give it 9"}})
        after(2, why), wrong += !says(text);
    after(2, "has_players", 0, 8), wrong += !says("training waits for games. Start more players");
    report("causes that aren't named", wrong, 0);
}
// A run that leaves a GPU without work ends by itself, with a save that it goes on from
void check_starved(const fs::path& root) {
#ifndef __CUDACC__
    GpuWork::pretended = 0;  // one that never works
#endif
    const fs::path run = root / "starved";
    report("its exit status isn't 3", launch(run, {"--max-gpu-idle", "0"}) != 3, 0);
    report("its epochs, other than the first and three more", lines(run / "metrics.jsonl").size() != 4, 0);
    const std::string status = read_file(run / "status"), warnings = read_file(run / "warnings");
    report("its status or warnings don't say why", !status.starts_with("starved: for 3 epochs in a row over max_gpu_idle, 0. this") ||
           !warnings.starts_with("WARNING: this machine's GPU had nothing to do for "), 0);
    replace_file(run / "live", "max_gpu_idle 1\n");
    report("it doesn't go on from its save, to the end", launch(run) || lines(run / "metrics.jsonl").size() != 6 ||
           read_file(run / "status") != "finished", 0);
    report("its GPU's idle share isn't in the metrics", !(field(lines(run / "metrics.jsonl")[5], "gpu_idle_share") > 0), 0);
#ifndef __CUDACC__
    GpuWork::pretended = NAN;
    launch(root / "no-gpu", {"--max-gpu-idle", "0", "--epochs", "5"});
    report("a machine without a GPU has one that is idle", lines(root / "no-gpu/metrics.jsonl").size() != 5, 0);
#endif
}
#ifdef __CUDACC__
// The GPU's own clock counts its work and not the time between
void check_clock() {
    const int size = 1 << 26;
    char* bytes = device<char>(size);
    auto work = [&](int parts) {
        const GpuWork work;
        for (int i = 0; i < parts; i++) CHECK_CUDA(cudaMemsetAsync(bytes, i, size, stream()));
    };
    auto took = [&](int times, int pause) {
        const double before = GpuWork::seconds(), from = seconds_now();
        for (int i = 0; i < times; i++) {
            work(20);
            CHECK_CUDA(cudaStreamSynchronize(stream()));
            usleep(pause);
        }
        return std::pair{GpuWork::seconds() - before, seconds_now() - from};
    };
    took(1, 0);
    const auto [busy, all] = took(5, 20'000);
    report("work counts for nothing, or pauses of 0.1 s in all for work", busy <= 0 || busy > all - 0.1, 0);
    const double before = GpuWork::seconds();
    for (int i = 0; i < 600; i++) work(1);  // more than it keeps account of at once
    CHECK_CUDA(cudaStreamSynchronize(stream()));
    report("6 times as much work isn't more than 3 times as long", GpuWork::seconds() - before < 3 * busy, 0);
}
// The timing itself, once each, leaves nothing on the GPU, and what was there before stays
void check_scope() {
    auto on_gpu = [](const void* p) {
        cudaPointerAttributes a;
        CHECK_CUDA(cudaPointerGetAttributes(&a, p));
        return a.type == cudaMemoryTypeDevice;
    };
    RunSettings s = defaults();
    s.trainer.head_weights = {1, 1, 1};
    const char* before = device<char>(1000);
    const size_t count = Scope::given.size();
    for (const char* name : {"tile", "play_batch"})
        report("no speed is found", !(Speeds<Game, Network, GameHeads>()(name, s, INFINITY) > 0), 0);
    report("arrays kept after timing", Scope::given.size() - count, 0);
    const char* within;
    {
        Scope scope;
        within = device<char>(1 << 26);
        report("an array isn't there", !on_gpu(within), 0);
    }
    report("it is still there after its scope, or one from before isn't", on_gpu(within) + !on_gpu(before), 0);
}
#endif
template <class H = GameHeads>
std::string refusal(const std::string& text, bool running) {  // the message, empty if there is none
    try {
        Settings<Nim, H>(defaults()).changed(text, running);
        return "";
    } catch (const std::exception& e) {
        return e.what();
    }
}
}  // namespace

int main() {
    const fs::path root = fs::temp_directory_path() / ("run_test." + std::to_string(getpid()));
    const fs::path whole = root / "whole", halted = root / "halted", branch = root / "branch";
    int unseen = 0;  // changes self-play didn't get, or got too early
    // what a person does while either run goes on, by the epoch that plays
    auto person = [&](const RandomPlay& s) {
        unseen += s.settings.full.visits != (plays < 3 ? 128 : 5);
        unseen += s.choice.halflife != 3 || s.choice.end != (plays < 3 ? 0 : 0.5f);
        if (plays == 2)
            replace_file(directory / "live", "learning_rate 0.003\nlength_weight 0\n\nepochs 8\nfull_visits 5\ntemperature_end 0.5\n");
        if (plays == 3) replace_file(directory / "live", "weight_decay 0.5\nlearning_rate 2\n");  // refused whole
        if (plays == 4) replace_file(directory / "live", "weight_decay 0.02\npasses 3\naverage_epochs 2\n");  // for epoch 5, stopped or not
    };
    on_play = person, plays = 0;
    report("a run fails", launch(whole), 0);
    const auto whole_norms = norms;

    // the same, stopped inside an epoch, during self-play twice, and at an epoch's last step
    on_play = [&](const RandomPlay& s) {
        person(s);
        if (plays == 4 || plays == 5) raise(SIGTERM);
    };
    plays = 0;
    int launches = 0;
    for (const int steps : {16 + 5, 0, 0, 12 + 12, 0}) {
        stop_in = steps, launches++;
        report("a stopped or resumed run fails", launch(halted), 0);
        printf("   it is %s\n", read_file(halted / "status").c_str());
        if (read_file(halted / "status") == "finished") break;
    }
    on_play = nullptr, stop_in = 0;
    report("launches it took, not 5", abs(launches - 5), 0);
    // all but the seconds since the last epoch, which are in the metrics so far
    auto state = [](const fs::path& run) {
        const std::string all = read_file(run / "state");
        const size_t from = all.find("the epoch's metrics so far"), to = all.find("epoch, 4 bytes");
        return from < to && to < all.size() ? all.substr(0, from - 72) + all.substr(to) : "";
    };
    report("the state differs", state(whole) != state(halted) || state(whole).empty(), 0);
    const std::vector<std::string> rows = lines(whole / "metrics.jsonl"), others = lines(halted / "metrics.jsonl");
    report("epochs in the metrics, not 8", abs(int(rows.size()) - 8) + abs(int(others.size()) - 8), 0);
    if (failed) return printf("%d checks FAILED\n", failed), 1;

    int weights = 0, steps = 0, rates = 0, tended = 0, unsteady = 0;
    double metrics = 0, sums = 0, spikes = 0, entropies = 0, unlike = 0;  // sums, so that a NaN stays
    for (int e = 0; e < 8; e++) {
        const std::string name = "weights/00000" + std::to_string(e) + ".weights";
        weights += read_file(whole / name) != read_file(halted / name) || read_file(whole / name).empty();
        steps += field(rows[e], "step") != e || field(others[e], "step") != e;
        tended += field(rows[e], "tended") != e;
        tended += e && field(rows[e], "fresh_weight") == field(rows[e - 1], "fresh_weight");
        for (const std::string& row : {rows[e], others[e]}) {
            rates += float(field(row, "learning_rate")) != (e < 3 ? 0.02f : 0.003f);
            const double sum =
                field(row, "policy_loss") + field(row, "value_loss") + field(row, "length_loss") * (e < 3);
            sums += fabs(sum / field(row, "loss") - 1);
        }
        std::vector<double> steps_norms = whole_norms.at(e + 1);
        std::sort(steps_norms.begin(), steps_norms.end());
        const size_t n = steps_norms.size();
        const double middle = (steps_norms[(n - 1) / 2] + steps_norms[n / 2]) / 2, most = steps_norms.back();
        spikes += fabs(field(rows[e], "grad_norm_max") / most - 1) + fabs(field(rows[e], "grad_norm_median") / middle - 1) +
                  fabs(field(rows[e], "grad_norm_spike") / (most / middle) - 1);
        // once the learning rate is low, a step moves little and the loss is steady
        const double jump = field(rows[e], "loss_spike"), ratio = field(rows[e], "update_ratio");
        unsteady += !(jump >= 1 && (e < 3 || jump < 1.3)) + !(ratio > 0 && ratio < 0.1);
        entropies += fabs((field(rows[e], "policy_kl") + field(rows[e], "policy_target_entropy")) /
                          field(rows[e], "policy_loss") - 1) + !(field(rows[e], "policy_kl") > 0);
        for (const char* m : DATA_METRIC_NAMES)
            unlike += fabs(field(rows[e], std::string("data_") + m) - field(rows[e], std::string("want_data_") + m));
        for (const char* m : {"loss", "policy_loss", "value_loss", "length_loss", "grad_norm", "grad_norm_max",
                              "grad_norm_median", "grad_norm_spike", "loss_spike", "policy_kl", "policy_target_entropy",
                              "weight_norm", "update_ratio", "length_error", "positions_made",
                              "positions_trained", "buffer_samples", "moves_left", "games_finished", "fresh_weight",
                              "data_target_prior_kl", "data_value_bias"})
            metrics += fabs(field(rows[e], m) / field(others[e], m) - 1);
    }
    report("published weights that differ", weights, 0);
    report("the metrics differ by", metrics, 1e-5);
    report("the gradients' largest and median norm, off by", spikes, 1e-4);
    report("epochs with a strange loss_spike or update_ratio", unsteady, 0);
    report("the policy's divergence and entropy aren't its loss, by", entropies, 1e-5);
    report("what self-play made isn't measured by the network it had, by", unlike, 1e-5);
    report("rows of another epoch", steps, 0);
    report("epochs the network didn't tend, or as the one before", tended, 0);
    report("epochs with another learning rate", rates, 0);
    report("the loss isn't its heads' by weight, by", sums, 1e-5);
    report("steps with another weight of the length head", unweighed, 0);
    report("steps by another learning rate", unhurried, 0);
    report("epochs whose self-play had other settings", unseen, 0);
    for (const fs::path& run : {whole, halted}) {
        const std::vector<std::string> changes = lines(run / "changes.jsonl");
        report("changes recorded, other than one at epoch 3 and one at 5", changes.size() != 2 ||
               field(changes[0], "step") != 3 || field(changes[0], "epochs") != 8 ||
               !std::isnan(field(changes[0], "weight_decay")) || field(changes[1], "step") != 5 ||
               field(changes[1], "average_epochs") != 2, 0);
    }
    double owed = 0, most = 0;  // positions to train on, 4 times each and 3 from epoch 5 on: less than a batch stays
    for (int e = 0; e < 8; e++) {
        owed += field(rows[e], "positions_made") * (e < 5 ? 4 : 3) - field(rows[e], "positions_trained");
        most = std::max(most, fabs(owed));
    }
    double measuring = 0;
    for (const std::string& row : rows) measuring += field(row, "own_metrics_seconds") > field(row, "other_seconds");
    report("own metrics called other than once an epoch, or untimed", fabs(field(rows[7], "calls") - 8) + measuring, 0);
    report("an epoch leaves positions to train on, or trains on too many, by", most, 127);
    for (const char* loss : {"policy_loss", "value_loss", "length_loss"})
        report((std::string(loss) + " at the end, of the first epoch's").c_str(), field(rows[7], loss) / field(rows[0], loss), 0.95);

    // a crash, in the second epoch after a save, that leaves half a line; and one before the first epoch ends
    const fs::path crashed = root / "crashed";
    int crash_at = 0;
    on_play = [&](const RandomPlay& s) {
        person(s);
        if (plays == crash_at) throw std::runtime_error("made to crash");
    };
    plays = 0;
    report("a run made to crash at once doesn't", launch(crashed) == 0 || !fs::exists(crashed / "state"), 0);
    crash_at = 5;
    report("or later", launch(crashed) == 0 || lines(crashed / "metrics.jsonl").size() != 5, 0);
    if (FILE* f = fopen((crashed / "metrics.jsonl").c_str(), "a")) fputs("{\"step\": 5, \"ti", f), fclose(f);
    crash_at = -1, plays = 4;  // it goes on from epoch 4, with the weights of 3
    fs::remove(crashed / "weights/000004.weights");
    report("one that crashed fails to go on", launch(crashed), 0);
    on_play = nullptr;
    int other = state(crashed) != state(whole) || lines(crashed / "changes.jsonl").size() != 2;
    const std::vector<std::string> again = lines(crashed / "metrics.jsonl");
    for (size_t e = 0; e < again.size(); e++) other += field(again[e], "step") != e;
    report("its state or logs, other than those of a run that didn't", other + (again.size() != 8), 0);

    // the last average: the one before, moved to the last weights by 1 / (1 + 7 / 10)
    const std::string saved = read_file(whole / "state");
    std::vector<real_t> average, raw(nim::SIZE), got;
    for (auto [values, file] : {std::pair{&average, "weights/000006.weights"}, {&got, "weights/000007.weights"}})
        for (const Tensor& t : read_weights(whole / file)) values->insert(values->end(), t.values.begin(), t.values.end());
    const size_t bytes = nim::SIZE * sizeof(real_t);
    memcpy(raw.data(), &saved[saved.find("weights, " + std::to_string(bytes) + " bytes") + 64], bytes);
    average.resize(nim::SIZE), got.resize(nim::SIZE);
    move_average(GameNetwork::params(), average, raw, 1 / 1.7f);
    double off = 0;
    for (int i = 0; i < nim::SIZE; i++) off = checks::worse(off, fabs(double(average[i]) - got[i]));
    report("the last average, off by", off, 1e-6);

    // another run from its save, with a smaller buffer
    launch(whole);  // resumes the finished run, which ends at once
    const std::string last = whole / "weights/000007.weights";
    auto launch_branch = [&](const char* epochs) {
        return launch(branch, {"--from", whole, "--epochs", epochs, "--buffer", "300", "--seed", "5", "--save-every", "3"}, last);
    };
    report("a branch past its epochs starts", launch_branch("8") == 0 || !launch(branch, {"--from", whole}, last), 0);
    int unsaved = 0;
    on_play = [&](const RandomPlay&) { unsaved += !fs::exists(directory / "state"); };
    report("a branch fails", launch_branch("9"), 0);
    on_play = nullptr;
    report("it plays before it can go on after a crash", unsaved, 0);
    report("its epochs, other than the ninth", lines(branch / "metrics.jsonl").size() != 1 ||
           field(lines(branch / "metrics.jsonl")[0], "step") != 8, 0);
    // nor from a save of another network, or one from before saves had the list of its tensors
    const std::string list = "the network's tensors";
    const size_t named = saved.find(list), text = named + 64, length = saved.find("sizes of the logs") - text;
    std::string renamed = saved, older = saved;
    renamed[text] ^= 1, older.erase(named - 72, 72 + 64 + length);
    int started = named == saved.npos;
    for (const std::string& other : {renamed, older}) {
        fs::create_directories(root / "other");
        replace_file(root / "other/state", other);
        started += launch(root / "refused", {"--from", root / "other", "--epochs", "9"}, last) == 0;
    }
    report("runs from another network's save, or an older one", started, 0);
    // a new run from its last weights
    const fs::path fresh = root / "fresh";
    report("a run from a file of weights fails", launch(fresh, {"--from", last, "--epochs", "1"}, last), 0);
    const std::string first = read_file(fresh / "metrics.jsonl");
    report("its epoch, positions or loss, other than a new run's from good weights",
           lines(fresh / "metrics.jsonl").size() != 1 || field(first, "step") != 0 ||
               field(first, "buffer_samples") != field(first, "positions_made") ||
               !(field(first, "value_loss") < field(rows[0], "value_loss")), 0);
    report("networks played with or measured, not the newest published", foreign, 0);

    // the weights file's names and shapes
    const std::vector<Tensor> tensors = read_weights(last);
    const std::vector<Param> params = GameNetwork::params();
    int wrong = tensors.size() != params.size() + 2;
    for (size_t i = 0; !wrong && i < params.size(); i++)
        wrong += tensors[i].name != params[i].name || tensors[i].shape != params[i].shape;
    for (size_t i : {0, 1})
        wrong += !wrong && (tensors[params.size() + i].name != (i ? "norm.var" : "norm.mean") ||
                            tensors[params.size() + i].shape != std::vector{nim::HIDDEN});
    report("tensors with another name or shape", wrong, 0);

    // files of other networks, which are refused by the tensor's name
    int unnamed = 0;
    for (const char* what : {"has no ", "shape", "hasn't"}) {
        std::vector<Tensor> other = tensors, wanted = tensors;
        const std::string name = other[1].name;
        if (what[0] == 's') other[1].shape.push_back(1);
        else (what[3] == ' ' ? other : wanted).erase((what[3] == ' ' ? other : wanted).begin() + 1);
        write_weights(root / "other.weights", other);
        std::string message;
        try {
            read_weights(root / "other.weights", wanted);
        } catch (const std::exception& e) {
            message = e.what();
        }
        unnamed += message.find(what) == std::string::npos || message.find(name) == std::string::npos;
    }
    report("files of other networks taken, or refused without the tensor", unnamed, 0);

    // refusals
    int taken = launch(root / "none", {"--wieght", "3"}) == 0;
    taken += launch(root / "none", {"--batch"}) == 0;
    for (const std::string bad : {"wieght 3", "learning_rate 2", "learning_rate nan", "learning_rate 0.1x", "learning_rate",
                                  "batch 1.5", "batch 0"})
        taken += refusal(bad, false).find(bad.substr(0, bad.find(' '))) == std::string::npos;
    taken += refusal("positions 100", false).empty() + refusal("buffer 100", false).empty();
    taken += refusal("seed 3", true).find("seed can't change") == std::string::npos;
    taken += !refusal("learning_rate 1e-4\n  policy_weight 2 \n", true).empty();
    const std::string scales = "full_value_scale 8\nfast_value_scale 8\n";
    for (const bool running : {false, true})
        taken += refusal<Heads<Policy<Nim>, Points>>("full_value_scale 8", running).find("points") == std::string::npos;
    taken += !refusal<Heads<Policy<Nim>, Points>>(scales, false).empty();
    report("settings wrongly taken or refused", taken, 0);

    check_changes(root);
    check_kept(root), check_trees(root);
    {  // hyperbolic auto-scaling replay buffer grows buffer_samples along B*N/(H+N)
        const fs::path grow = root / "buffer_grow";
        int bad = launch(grow, {"--epochs", "5", "--positions", "512", "--batch", "64", "--buffer", "1500",
                                "--buffer-half", "1500", "--passes", "1"});
        const auto rows = lines(grow / "metrics.jsonl");
        bad += int(rows.size()) != 5;
        for (int e = 0; e < int(rows.size()); e++) {
            const int want = std::max(64, buffer_window(1500, 1500, int64_t(e + 1) * 512));
            const int got = int(std::llround(field(rows[e], "buffer_samples")));
            bad += got != want;
        }
        report("auto-scaling replay buffer window wrong", bad, 0);
    }
    check_choice();
    check_sizes(root);
    check_idle();
    check_starved(root);
#ifdef __CUDACC__
    check_clock();
    check_scope();
#endif

    fs::remove_all(root);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}

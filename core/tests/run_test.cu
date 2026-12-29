// A training run of the toy, through its command line: it learns, `live` changes it, and one that
// is stopped and resumed ends with the very bytes of one that isn't.
#include "../gpu.h"
#include "../real.h"

#include <cmath>
#include <functional>

// The test looks on as each training step launches the optimizer: the launch with these arguments
namespace {
void launches_step(real_t*, real_t*, real_t*, const real_t* grads, const float*, int, float learning_rate, float, double,
                   double, real_t*);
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
void launches_step(real_t*, real_t*, real_t*, const real_t* grads, const float*, int, float learning_rate, float, double,
                   double, real_t*) {
    bool none = true;  // of the gradients of the length's own weights
    for (real_t g : to_host(grads + nim::W2 + 7 * nim::HIDDEN, nim::HIDDEN)) none &= g == 0;
    unweighed += none != (plays > 3);
    unhurried += learning_rate != (plays > 3 ? 0.003f : 0.02f);
    if (--stop_in == 0) raise(SIGTERM);
}
struct Network : GameNetwork {
    using GameNetwork::GameNetwork;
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

int foreign;                  // networks played with or measured that weren't the newest published
std::string newest;           // the .weights file expected, if any
fs::path directory;           // of the run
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
    void set_network(const real_t* weights, Statistics statistics) { check_network(weights, statistics); }
    std::vector<Sample<Nim>> play(int positions) {
        if (on_play) on_play(*this);
        plays++;
        return RandomPlay::play(positions);
    }
};

RunSettings defaults() {
    RunSettings s;
    s.epochs = 6, s.positions = 512, s.passes = 4, s.buffer = 1500, s.learning_rate = 0.02f, s.save_every = 2;
    s.statistics_batches = 4, s.trainer.batch = 128, s.trainer.weight_decay = 0.01f;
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
    };
    return run<Game, Network, GameHeads, ByTemperature, Play>(argv.size(), argv.data(), defaults(), own,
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
};
template <class H = GameHeads>
std::string refusal(const std::string& text, bool running) {  // the message, empty if there is none
    try {
        Settings<H>(defaults()).changed(text, running);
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
        if (plays == 4) fs::remove(directory / "live");
    };
    on_play = person, plays = 0;
    report("a run fails", launch(whole), 0);

    // the same, stopped inside an epoch, during self-play, and at an epoch's last step
    on_play = [&](const RandomPlay& s) {
        person(s);
        if (plays == 4) raise(SIGTERM);
    };
    plays = 0;
    int launches = 0;
    for (const int steps : {16 + 5, 0, 16 + 16, 0}) {
        stop_in = steps, launches++;
        report("a stopped or resumed run fails", launch(halted), 0);
        printf("   it is %s\n", read_file(halted / "status").c_str());
        if (read_file(halted / "status") == "finished") break;
    }
    on_play = nullptr, stop_in = 0;
    report("launches it took, not 4", abs(launches - 4), 0);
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

    int weights = 0, steps = 0, rates = 0, tended = 0;
    double metrics = 0, sums = 0;  // sums, so that a NaN stays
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
        for (const char* m : {"loss", "policy_loss", "value_loss", "length_loss", "grad_norm", "positions_made",
                              "positions_trained", "buffer_samples", "moves_left", "games_finished", "fresh_weight"})
            metrics += fabs(field(rows[e], m) / field(others[e], m) - 1);
    }
    report("published weights that differ", weights, 0);
    report("the metrics differ by", metrics, 1e-5);
    report("rows of another epoch", steps, 0);
    report("epochs the network didn't tend, or as the one before", tended, 0);
    report("epochs with another learning rate", rates, 0);
    report("the loss isn't its heads' by weight, by", sums, 1e-5);
    report("steps with another weight of the length head", unweighed, 0);
    report("steps by another learning rate", unhurried, 0);
    report("epochs whose self-play had other settings", unseen, 0);
    const std::vector<std::string> changes = lines(whole / "changes.jsonl");
    report("changes recorded, other than one at epoch 3", changes.size() != 1 || field(changes[0], "step") != 3 ||
           field(changes[0], "epochs") != 8 || !std::isnan(field(changes[0], "weight_decay")), 0);
    double made = 0, trained = 0;
    for (const std::string& row : rows) made += field(row, "positions_made"), trained += field(row, "positions_trained");
    double measuring = 0;
    for (const std::string& row : rows) measuring += field(row, "own_metrics_seconds") > field(row, "other_seconds");
    report("own metrics called other than once an epoch, or untimed", fabs(field(rows[7], "calls") - 8) + measuring, 0);
    report("times each position was trained on, not 4, by", fabs(trained / made - 4), 0.04);
    for (const char* loss : {"policy_loss", "value_loss", "length_loss"})
        report((std::string(loss) + " at the end, of the first epoch's").c_str(), field(rows[7], loss) / field(rows[0], loss), 0.95);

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
        return launch(branch, {"--from", whole, "--epochs", epochs, "--buffer", "300", "--seed", "5"}, last);
    };
    report("a branch past its epochs starts", launch_branch("8") == 0, 0);
    report("a branch fails", launch_branch("9"), 0);
    report("its epochs, other than the ninth", lines(branch / "metrics.jsonl").size() != 1 ||
           field(lines(branch / "metrics.jsonl")[0], "step") != 8, 0);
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
    int taken = launch(whole, {"--passes", "3"}) == 0;
    taken += launch(root / "none", {"--wieght", "3"}) == 0;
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

    fs::remove_all(root);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}

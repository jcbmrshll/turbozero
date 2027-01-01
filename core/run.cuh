// A training run: self-play makes positions, training learns from them, and the weights' average
// plays the next games. A game's program is games/<name>/train.cu, which calls run() below.
#pragma once
#include <functional>
#include <utility>

#include "data_metrics.cuh"
#include "distributed.cuh"
#include "files.h"
#include "gpu_idle.h"
#include "replay.cuh"
#include "selfplay.cuh"
#include "settings.cuh"
#include "sizes.cuh"
#include "trainer.cuh"

// A game's own metrics, if it has any: called after each epoch, it adds names and numbers to
// `metrics`. It may run the epoch's network, in one of its own GameNetworks in PLAY mode
template <class G>
struct EpochEnd {
    int epoch;
    const std::vector<Sample<G>>& made;  // the epoch's new positions
    const real_t* weights;               // averaged, as published, and their statistics; on the GPU
    Statistics statistics;
};
template <class G>
using OwnMetrics = std::function<void(const EpochEnd<G>& end, Metrics& metrics)>;

// `Source` makes the positions: SelfPlay, or a test's own class with its constructor, `settings`, `starts`,
// `choice`, `endgame`, `metrics`, set_network, play, keep and keep_trees. Its play may return none if a stop was asked for.
// For runs on several machines go_on, `made`, `epoch` and `epochs` too
template <GameLike G, NetworkLike<G> N, class H, class C, class E, class Source, class A = NoAuxiliary>
class Run {
    static_assert(value_head(H{}) < H::COUNT, "no head has a value for the search");

  public:
    // `flags` are those of the command lines so far, "name value" a line
    Run(const std::string& directory, const Settings<G, H, C, E, A>& settings, const std::string& flags, const OwnMetrics<G>& own)
        : directory(directory), flags(flags), settings(settings), own(own), random{uint64_t(settings.seed)},
          trainer(settings.trainer), replay(settings.buffer), source(settings.selfplay, settings.starts, value_head(H{}), random.next()) {
        average = initial_weights(N::params(), random);
        to_device(trainer.state.weights, average.data(), size);
        to_device(gpu_average, average.data(), size);
        to_device(statistics.var, std::vector<real_t>(N::STATISTICS, 1).data(), N::STATISTICS);
        std::filesystem::remove(directory + "/warnings");  // an earlier start's
        if (settings.distributed) actors.emplace(directory);
    }

    static constexpr int STARVED = 3;
    int train() {  // returns the program's exit status: 0, or STARVED if a GPU had too little to do
        bool starved = false;
        while (!starved) {
            // the file is for whoever starts players: it is there while some are on their way
            if (!begun) watch.begin(epoch, std::filesystem::exists(directory + "/play/awaited"));
            if (!training()) {  // a stopped run may go on from between two steps
                if (stop_asked) break;
                if (!begun) {
                    change_settings();
                    if (epoch >= settings.epochs) break;
                    begun = true;
                    // first of all, so that a new run too can go on after a crash
                    if (saved < 0 || (epoch > saved && (epoch % settings.save_every == 0 || keeps()))) save();
                }
                play();
                if (made.empty()) break;  // asked to stop
            }
            take_steps();
            if (training()) break;  // asked to stop
            tend_the_network();
            move_the_average();
            publish();
            log();
            epoch++, begun = false;
            starved = !watch.verdict.empty() && epoch < settings.epochs && !stop_asked;
        }
        save();
        if (actors && !stop_asked) send_network(directory, epoch - 1, settings.text(), published(), true);
        ended(starved ? "starved: " + watch.verdict : stop_asked ? "stopped" : "finished");
        return starved ? STARVED : 0;
    }

    // goes on where the run that saved `path` was, by this run's settings from here on
    void resume(const std::string& path) {
        const std::string given = flags;
        Settings<G, H, C, E, A> next = settings;
        StateFile file(path, false);
        keep(file);
        Settings<G, H, C, E, A> had = std::exchange(settings, next);
        flags = given;
        const auto changes = settings.json(&had);
        if (had.distributed && actors) actors->keep(file);
        else if (had.distributed) Actors<G>(directory).keep(file);  // only to read past it
        const bool same_games = had.selfplay.games == settings.selfplay.games;
        if (same_games) source.keep(file);
        if (same_games && !actors) {
            std::optional<StateFile> trees;
            if (std::filesystem::exists(directory + "/trees")) trees.emplace(directory + "/trees", false);
            if (!trees || !source.keep_trees(*trees))
                printf("the save's search trees aren't here: its games go on with new ones\n");
        }
        saved = epoch;
        // What was logged after the save goes, half a line too, as those epochs come again
        for (auto [name, size] : {std::pair{"/metrics.jsonl", logged[0]}, {"/changes.jsonl", logged[1]}}) {
            const std::string log = read_file(directory + name);
            if (log.size() > size) replace_file(directory + name, log.substr(0, size));
        }
        printf("resuming at epoch %d of %d\n", epoch, settings.epochs);
        if (changes.empty()) return;
        if (!same_games) printf("the games under way begin anew, as there are %d now\n", settings.selfplay.games);
        record(changes);
        save();  // or a crash would undo them
    }
    // starts from another run's networks, positions and epoch, with this run's settings and new games
    void branch() {
        Settings<G, H, C, E, A> next = settings;
        const std::string given = flags;
        StateFile file(next.from + "/state", false);
        keep(file);
        Settings<G, H, C, E, A> theirs = std::exchange(settings, next);
        flags = given, live.clear(), random = {uint64_t(settings.seed)}, owed = 0, begun = false;
        now.clear(), made.clear(), reports.clear();
        Metrics gone_by;
        trainer.auxiliary.report(gone_by);
        if (epoch >= settings.epochs)
            throw std::runtime_error("epochs must be over " + std::to_string(epoch) + ", those " + next.from +
                                     " has had: --epochs counts them too");
        printf("starting from %s, after its %d epochs, with its settings\n", next.from.c_str(), epoch);
        theirs.from = next.from;
        auto before = theirs.json(&next);
        std::string changed, gone;
        auto field = [](std::string& all, const std::string& name, const std::string& value) {
            all += (all.empty() ? "" : ", ") + ("\"" + name + "\": ") + value;
        };
        for (const auto& [name, value] : next.json(&theirs)) {
            printf("%s is %s, there it was %s\n", name.c_str(), value.c_str(), before[name].c_str());
            field(changed, name, "[" + before[name] + ", " + value + "]");
        }
        for (const auto& [name, line] : lines_by_name(unknown)) {
            printf("WARNING: %s has a setting that this program hasn't: %s", next.from.c_str(), line.c_str());
            field(gone, name, in_quotes(last_value(line)));
        }
        replace_file(directory + "/from.json", "{\"from\": " + in_quotes(next.from) + ", \"epochs\": " + std::to_string(epoch) +
                                                   ",\n \"changed\": {" + changed + "},\n \"unknown\": {" + gone + "}}\n");
    }

    // a new run, but from a file of weights
    void start(const std::string& path) {
        const std::vector<real_t> all = from_tensors(read_weights(path), path, in_files);
        std::copy_n(all.begin(), size, average.begin());
        to_device(trainer.state.weights, average.data(), size);
        to_device(gpu_average, average.data(), size);
        to_device(statistics.mean, all.data() + size, N::STATISTICS);
        to_device(statistics.var, all.data() + size + N::STATISTICS, N::STATISTICS);
        printf("starting anew, from the weights in %s\n", path.c_str());
    }

    void ended(const std::string& how) {
        replace_file(directory + "/status", how == "finished" ? how : how + " (in " + doing + ")");
    }

  private:
    // The parts of an epoch, in order

    void change_settings() {
        const std::string text = read_file(directory + "/live");
        if (text == live || text == refused) return;
        try {
            // only what is new in it, as a flag may have changed the others since
            Settings<G, H, C, E, A> next = settings.changed(new_lines(text, live), true);
            live = text;
            const auto changes = next.json(&settings);
            if (changes.empty()) return;
            record(changes);
            settings = next;
        } catch (const std::exception& e) {
            refused = text;
            printf("epoch %d: nothing in %s/live was taken: %s\n", epoch, directory.c_str(), e.what());
        }
    }
    void record(const std::map<std::string, std::string>& changes) {
        append_row(directory + "/changes.jsonl", epoch, changes);
        for (const auto& [name, value] : changes) printf("epoch %d: %s is now %s\n", epoch, name.c_str(), value.c_str());
    }

    void play() {
        activity("self-play");
        before_play = meter.lap();
        source.settings = settings.selfplay, source.starts = settings.starts;
        source.choice = settings.choice, source.endgame = settings.endgame;
        source.set_network(gpu_average, statistics);
        if (actors) {
            send_network(directory, epoch - 1, settings.text(), published(), false);
            made = actors->gather(source, settings, epoch, watch);
        } else made = source.play(settings.positions);
        playing = meter.lap();
        Metrics metrics = actors ? std::exchange(actors->metrics, {}) : source.metrics;
        const double seconds = lap(), here = actors ? metrics["learner_wait_seconds"] : seconds;
        now["selfplay_seconds"] += here, now["other_seconds"] += seconds - here;
        if (made.empty()) return;
        now.insert(metrics.begin(), metrics.end());
        measure_made(made, gpu_average, statistics, Random{uint64_t(epoch)}, now);
        now["other_seconds"] += lap();
        replay.add(made.data(), made.size());
        if (settings.buffer_half > 0) {
            const int64_t seen = int64_t(epoch + 1) * settings.positions;
            replay.trim(std::max(settings.trainer.batch, buffer_window(settings.buffer, settings.buffer_half, seen)));
        }
        owed += made.size() * double(settings.passes);
        now["positions_made"] += made.size();
    }

    bool training() const { return owed >= settings.trainer.batch; }  // a step at least is still to do
    void take_steps() {
        activity("training");
        trainer.settings = settings.trainer, trainer.auxiliary.options = settings.auxiliary;
        trainer.options = settings.head_options, trainer.options.know(settings.endgame);
        while (training() && !stop_asked) {
            replay.draw(random, settings.trainer.batch, batch);
            trainer.step(batch, settings.learning_rate);
            owed -= settings.trainer.batch;
        }
        for (double number : trainer.read_reports()) {
            if (!std::isfinite(number)) throw std::runtime_error("a loss, the gradient or a weight isn't finite");
            reports.push_back(number);
        }
        if (!training()) trainer.auxiliary.report(now);  // an epoch may go on in another program
        now["train_seconds"] += lap();
    }

    void tend_the_network() {
        // from the seed and the epoch alone, so that a resumed run has it too
        Random own{Random{uint64_t(settings.seed) << 32 | uint64_t(epoch)}.next()};
        trainer.between_epochs(epoch, own, now);
    }

    // and takes the statistics of the averaged weights, which none of the training steps used
    void move_the_average() {
        const float share = 1 / std::min(settings.average_epochs, 1 + epoch / 10.f);  // looks back less at first
        move_average(N::params(), average, to_host(trainer.state.weights, size), share);
        to_device(gpu_average, average.data(), size);
        trainer.statistics_begin(gpu_average);
        for (int i = 0; i < settings.statistics_batches; i++) {
            replay.draw(random, settings.trainer.batch, batch);
            trainer.statistics_add(batch);
        }
        trainer.statistics_finish(statistics);
    }

    std::vector<Tensor> published() const {  // the averaged weights and their statistics
        std::vector<real_t> all = average;
        for (const real_t* values : {statistics.mean, statistics.var}) {
            const std::vector<real_t> host = to_host(values, N::STATISTICS);
            all.insert(all.end(), host.begin(), host.end());
        }
        return to_tensors(all, in_files);
    }
    void publish() {
        char name[32];
        snprintf(name, sizeof name, "/weights/%06d.weights", epoch);
        write_weights(directory + name, published());
    }

    void log() {
        now["other_seconds"] += lap();
        Metrics owned;
        if (own) {
            own({epoch, made, gpu_average, statistics}, owned);
            now["own_metrics_seconds"] = lap();  // a part of the others
            now["other_seconds"] += now["own_metrics_seconds"];
        }
        add_step_metrics();
        watch_the_gpu();
        now["learning_rate"] = settings.learning_rate;
        now["weight_decay"] = settings.trainer.weight_decay, now["head_weight_decay"] = settings.trainer.head_weight_decay;
        now["buffer_samples"] = replay.size();
        now["epoch_seconds"] = now["selfplay_seconds"] + now["train_seconds"] + now["other_seconds"];
        now["positions_per_second"] = now["positions_made"] / now["epoch_seconds"];
        if (actors) now["passes_per_position_epoch"] = now["positions_trained"] / now["positions_made"];
        std::istringstream more(read_file(directory + "/add"));
        for (std::string name, value; more >> name >> value;) now[name] = atof(value.c_str());
        now.insert(owned.begin(), owned.end());
        std::map<std::string, std::string> fields;
        for (const auto& [name, value] : now) fields[name] = std::isfinite(value) ? shortest(float(value)) : "null";
        append_row(directory + "/metrics.jsonl", epoch, fields);
        printf("epoch %d:", epoch);
        for (const auto& [name, value] : now)  // a game's own, which can be many, are only in the file
            if (!owned.count(name)) printf(" %s %.4g", name.c_str(), value);
        printf("\n");
        now.clear(), made.clear(), reports.clear();
        fputs(watch.warnings.c_str(), stderr);
        if (watch.warnings != warned) replace_file(directory + "/warnings", warned = watch.warnings);
    }
    void watch_the_gpu() {
        const Usage rest = meter.lap(), all{before_play.seconds + playing.seconds + rest.seconds, 0, before_play.gpu + playing.gpu + rest.gpu};
        now["cpu_seconds"] = playing.cpu;
        if (std::isnan(all.gpu)) return;
        const Metrics& known = now;
        auto of = [&](const char* name) { return known.count(name) ? known.at(name) : 0; };
        Metrics did{{"seconds", all.seconds}, {"gpu_busy_seconds", all.gpu}, {"cpus", cpus()}, {"has_players", actors.has_value()},
                    {"leaf_wait_seconds", of("leaf_wait_seconds")}, {"solve_wait_seconds", of("solve_wait_seconds")},
                    {"outside_seconds", all.seconds - all.gpu - (playing.seconds - playing.gpu)}};
        if (playing.gpu > 0) did["cores_needed"] = now["cores_needed"] = cores_needed(playing.cpu, playing.gpu);
        now["gpu_idle_share"] = watch.look(actors ? "the learner" : "this machine", did, settings.max_gpu_idle);
    }
    // The means over the epoch's steps, and what a mean hides: the spikes that come before training blows up
    void add_step_metrics() {
        constexpr int NUMBERS = Trainer<G, N, H, A>::NUMBERS;
        const int steps = reports.size() / NUMBERS;
        std::vector<double> losses, grads;
        for (int s = 0; s < steps; s++) {
            const double *heads = &reports[s * NUMBERS], *errors = heads + H::COUNT, *norms = errors + H::COUNT + 1;
            const double entropy = errors[H::COUNT];
            double loss = 0;
            for (int h = 0; h < H::COUNT; h++) {
                loss += heads[h] * settings.trainer.head_weights[h];
                now[std::string(H::NAMES[h]) + "_loss"] += heads[h] / steps;
                if (has_error<G>(H{}, h)) now[std::string(H::NAMES[h]) + "_error"] += errors[h] / steps;
            }
            losses.push_back(loss), grads.push_back(norms[trainer::GRAD_NORM]);
            now["loss"] += loss / steps;
            now["grad_norm"] += grads.back() / steps;
            now["policy_target_entropy"] += entropy / steps;
            now["policy_kl"] += (heads[0] - entropy) / steps;  // of what it learns to the network's
            now["weight_norm"] += norms[trainer::WEIGHT_NORM] / steps;
            now["update_ratio"] += norms[trainer::UPDATE_NORM] / norms[trainer::WEIGHT_NORM] / steps;
        }
        std::sort(losses.begin(), losses.end()), std::sort(grads.begin(), grads.end());
        auto median = [&](const std::vector<double>& v) { return (v[(steps - 1) / 2] + v[steps / 2]) / 2; };
        now["grad_norm_max"] = grads.back(), now["grad_norm_median"] = median(grads);
        now["grad_norm_spike"] = grads.back() / median(grads);
        now["loss_spike"] = losses.back() / median(losses);
        now["positions_trained"] = double(steps) * settings.trainer.batch;
    }

    // Whether the next save stays. Not a new run's first, which it has from another, nor a second one after as
    // many epochs, as when a run goes on by other settings: those may have cut its buffer
    bool keeps() const { return settings.keep_every && saved >= 0 && saved != epoch && epoch % settings.keep_every == 0; }
    void save() {
        replace_file(directory + "/status", doing + ", saving");
        now["other_seconds"] += lap();
        logged[0] = read_file(directory + "/metrics.jsonl").size();
        logged[1] = read_file(directory + "/changes.jsonl").size();
        StateFile file(directory + "/state", true);
        keep(file);
        if (actors) actors->keep(file);
        source.keep(file);
        // Large, so only the newest save has them. A crash between the two leaves trees of another moment than
        // the state, which are not taken
        if (!actors) {
            StateFile trees(directory + "/trees", true);
            source.keep_trees(trees), trees.place();
        }
        file.place();
        if (actors) actors->saved();
        if (keeps()) {
            char name[32];
            snprintf(name, sizeof name, "/states/%06d", epoch);
            const std::string kept = directory + name;
            std::filesystem::create_directories(kept), std::filesystem::remove(kept + "/state");
            std::filesystem::create_hard_link(directory + "/state", kept + "/state");  // one file under two names
            printf("it stays as %s\n", kept.c_str());
        }
        saved = epoch;
        const double seconds = lap();
        now["other_seconds"] += seconds;
        printf("saved at epoch %d, in %.2f s\n", epoch, seconds);
    }

    // everything a run goes on from but self-play's, which a branch leaves behind
    void keep(StateFile& file) {
        std::string text = settings.text(), metrics;
        for (const auto& [name, value] : now) metrics += name + " " + shortest(value) + "\n";
        file.text("the flags it was given", flags), file.text("the settings", text);  // first: read alone too
        file.text("`live` as last read", live);
        file.text("the epoch's metrics so far", metrics);
        const std::string tensors = tensor_list();
        std::string theirs = tensors;
        file.text("the network's tensors", theirs);
        if (theirs != tensors) {
            const size_t at = std::mismatch(tensors.begin(), tensors.end(), theirs.begin(), theirs.end()).first - tensors.begin();
            const size_t line = at ? tensors.rfind('\n', at - 1) + 1 : 0;
            throw std::runtime_error("the save is of another network: this program's differs from \"" +
                                     tensors.substr(line, tensors.find('\n', line) - line) + "\" on");
        }
        file("sizes of the logs", logged, 2);
        file("epoch", &epoch, 1), file("whether it has begun", &begun, 1);
        file("owed", &owed, 1), file("random", &random, 1);
        size_t count = made.size();
        file("the epoch's new positions", &count, 1);
        made.resize(count);
        file("them", made.data(), count);
        count = reports.size();
        file("numbers its steps reported", &count, 1);
        reports.resize(count);
        file("those", reports.data(), count);
        file("trainer's steps", &trainer.state.steps, 1);
        file.on_gpu("weights", trainer.state.weights, size);
        file.on_gpu("mean gradients", trainer.state.mu, size);
        file.on_gpu("mean squares", trainer.state.nu, size);
        file.on_gpu("running means", trainer.state.running.mean, N::STATISTICS);
        file.on_gpu("running variances", trainer.state.running.var, N::STATISTICS);
        file("average", average.data(), size);
        file.on_gpu("average's means", statistics.mean, N::STATISTICS);
        file.on_gpu("average's variances", statistics.var, N::STATISTICS);
        replay.keep(file);
        if (file.saving ? trainer.auxiliary.learned() : file.next_is(A::KEPT)) trainer.auxiliary.keep(file);
        if (file.saving) return;
        unknown.clear(), settings = settings.changed(text, false, &unknown);
        to_device(gpu_average, average.data(), size);
        std::istringstream lines(metrics);
        for (std::string name, value; lines >> name >> value;) now[name] = std::stod(value);
    }

    // each tensor's name, its place in the weights, means and variances, and its shape
    static std::string tensor_list() {
        std::string text;
        for (const Param& p : in_files) {
            text += p.name + " " + std::to_string(p.offset);
            for (int d : p.shape) text += " " + std::to_string(d);
            text += "\n";
        }
        return text;
    }

    void activity(const char* what) {
        doing = "epoch " + std::to_string(epoch) + "/" + std::to_string(settings.epochs) + ": " + what;
        replace_file(directory + "/status", doing);
    }
    double lap() {  // seconds since the last call
        const double before = std::exchange(clock, seconds_now());
        return clock - before;
    }

    static inline const int size = size_of(N::params());
    static inline const std::vector<Param> in_files = file_tensors(N::params(), N::STATISTICS);
    const std::string directory;
    std::string flags, unknown;  // the second: the lines of a save's settings that this program hasn't
    Settings<G, H, C, E, A> settings;
    std::string live, refused, doing = "starting";  // the file as last taken, and as not; the status
    const OwnMetrics<G> own;
    Random random;
    Trainer<G, N, H, A> trainer;
    Replay<G> replay;
    Source source;
    std::optional<Actors<G>> actors;  // if other machines play too
    DataMetrics<G, N, H> measure_made;
    Sample<G>* batch = device<Sample<G>>(settings.trainer.batch);
    std::vector<real_t> average;
    real_t* gpu_average = device<real_t>(size);
    Statistics statistics{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};  // the average's
    int epoch = 0, saved = -1;
    bool begun = false;    // the epoch: its settings are taken, and a change to `live` is for the next
    size_t logged[2]{};    // bytes in metrics.jsonl and changes.jsonl, at the last save
    double owed = 0;  // positions to train on, for those made
    Metrics now;      // the epoch's so far
    std::vector<double> reports;  // of its steps so far (Trainer::read_reports)
    std::vector<Sample<G>> made;  // by the epoch's self-play
    double clock = seconds_now();
    Meter meter;
    Usage before_play{}, playing{};  // what the epoch had of the machine until its self-play, and during it
    IdleWatch watch;
    std::string warned;  // as in the file `warnings`
};

inline void read_settings(const std::string& state, std::string& flags, std::string& settings) {
    StateFile file(state, false);
    file.text("the flags it was given", flags), file.text("the settings", settings);
}
// Those of a new run: with --from, the other run's as they are in its save, but for what suits the machine.
// Then the flags
template <class S>
S settings_to_begin(const S& defaults, const std::string& flags) {
    S settings = defaults.changed(flags, false);
    if (!settings.from.empty() && !settings.from.ends_with(".weights")) {
        std::string theirs, text, unknown;
        read_settings(settings.from + "/state", theirs, text);
        settings = defaults.changed(text, false, &unknown);
        settings.sizes = defaults.sizes, settings.selfplay.play_batch = defaults.selfplay.play_batch;
        settings.distributed = defaults.distributed;
        settings = settings.changed(flags, false);
    }
    settings.starts.load();
    return settings;
}
// Those of the run in `directory` as it goes on: as they are in its save, and then the flags that are new. One
// it was given before changes nothing, as `live` may have changed that since. `flags` becomes all of them
template <class S>
S settings_to_go_on(const S& defaults, const std::string& directory, std::string& flags) {
    std::string before, text;
    read_settings(directory + "/state", before, text);
    S had = defaults.changed(text, false), asked = had, settings = had.changed(new_lines(flags, before), false);
    settings.starts.load();
    for (const auto& [name, value] : settings.json(&had))
        if (name == "seed" || name == "from")
            throw std::runtime_error(name + " can't be " + value + ": the run in " + directory + " goes on from its own save, " +
                                     (name == "seed" ? "with the random numbers it has" : "wherever it began") + ". --from " +
                                     directory + " in another directory starts another run");
    auto all = lines_by_name(before);
    for (const auto& [name, lines] : lines_by_name(flags)) all[name] = lines, asked.set(name, last_value(lines));
    flags.clear();
    for (const auto& [name, lines] : all) flags += lines;
    for (const auto& [name, value] : settings.json(&asked))
        printf("%s stays %s: `live` changed it after that flag was given\n", name.c_str(), value.c_str());
    return settings;
}

// The program: starts the run in --dir, or goes on with it if it has a saved state. `C` picks
// self-play's moves (move_choice.h) and `E` finds outcomes before a game is over (endgame.h), by the
// settings in `choice` and `endgame` unless the command line has others. `A` is what the network learns
// beside its heads' outputs (NoAuxiliary, in trainer.cuh).
// `Speed` times the sizes that depend on the GPU: a test's own makes the speeds up
template <GameLike G, NetworkLike<G> N, class H, class C = ByTemperature, class E = NoEndgame,
          class Source = SelfPlay<G, N, H, C, E>, class Speed = Speeds<G, N, H>, class A = NoAuxiliary>
int run(int argc, char** argv, const RunSettings& defaults = {}, const OwnMetrics<G>& own = nullptr,
        const C& choice = {}, const E& endgame = {}) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    stop_asked = 0;
    for (int s : {SIGTERM, SIGINT}) std::signal(s, [](int) { stop_asked = 1; });
    Settings<G, H, C, E, A> settings(defaults, choice, endgame);
    if constexpr (requires { N::sizes(); }) settings.sizes = N::sizes();
    std::string directory, plays_for, called, flags;
    std::set<std::string> given;
    try {
        for (int i = 1; i < argc || argc == 1; i += 2) {
            std::string name = argc == 1 ? "" : argv[i];
            if (!name.starts_with("--") || i + 1 == argc) {
                printf("usage: %s --dir DIRECTORY [--NAME VALUE ...], or --play DIRECTORY to play for a run\n\n"
                       "The settings and their defaults:\n%s", argv[0], settings.text().c_str());
                return 2;
            }
            name.erase(0, 2);
            std::replace(name.begin(), name.end(), '-', '_');
            if (name == "dir") directory = argv[i + 1];
            else if (name == "play") plays_for = argv[i + 1];
            else if (name == "name") called = argv[i + 1];
            else flags += name + " " + argv[i + 1] + "\n", given.insert(name);
        }
        if (!plays_for.empty()) return act<G, N, H, Source, Speed>(plays_for, called, settings, flags, given), 0;
        if (directory.empty()) throw std::runtime_error("--dir is needed: the run's directory");
        const std::string state = directory + "/state";
        const bool resumes = std::filesystem::exists(state);
        if (resumes) {
            settings = settings_to_go_on(settings, directory, flags);
        } else {
            settings = settings_to_begin(settings, flags);
            if constexpr (!std::is_void_v<Speed>) choose_sizes(settings, given, Speed());
            std::filesystem::create_directories(directory + "/weights");
            std::string config;
            for (const auto& [name, value] : settings.json())
                config += (config.empty() ? "{\n \"" : ",\n \"") + name + "\": " + value;
            replace_file(directory + "/config.json", config + "\n}\n");
        }
        settings.place_sizes();
        Run<G, N, H, C, E, Source, A> run(directory, settings, flags, own);
        if (resumes) run.resume(state);
        else if (settings.from.ends_with(".weights")) run.start(settings.from);
        else if (!settings.from.empty()) run.branch();
        try {
            return run.train();
        } catch (...) {
            run.ended("crashed");
            throw;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "%s: %s\n", argv[0], e.what());
        return 1;
    }
}

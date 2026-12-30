// Training on one machine while others play, for any game. They meet in the run's directory, by the files
// of exchange.h: a disk they share, or one that something else keeps the same. Nobody waits for anybody.
#pragma once
#include <unistd.h>

#include <deque>
#include <random>
#include <set>

#include "exchange.h"
#include "selfplay.cuh"
#include "settings.cuh"
#include "sizes.cuh"

// The learner's view of its actors
template <GameLike G>
class Actors {
  public:
    static inline double patience = 60;  // seconds until a file that isn't whole is given up, or an actor for gone
    static inline double pace = 0.2;     // seconds between two looks at what has arrived

    explicit Actors(const std::string& run) : folder(run + "/play/positions"), table(run + "/play/actors") {
        std::filesystem::create_directories(folder);
    }

    Metrics metrics;  // of the last gather(), as self-play's

    // At least `positions` new ones for epoch `epoch`: those that have arrived, and while they are too few,
    // others that `own` plays here. None if a stop was asked for: what was played is kept for the next call
    template <class Source>
    std::vector<Sample<G>> gather(Source& own, const RunSettings& s, int epoch) {
        const size_t wanted = s.positions;
        own.epoch = epoch - 1;
        while (look(s, epoch - 1), mine.samples.size() + waiting < wanted && !stop_asked) {
            const double from = seconds_now();
            mine.add(own.go_on([&] {
                return stop_asked || mine.samples.size() + waiting + own.made >= wanted || seconds_now() > from + pace;
            }), own.epochs);
            // its games go on where they were when it last had to wait, which may be long ago
            metrics["dropped_positions"] += mine.drop_before(epoch - 1 - most_epochs(s));
            add(metrics, own.metrics);
            metrics["learner_wait_seconds"] += seconds_now() - from;
        }
        metrics["learner_wait_seconds"] += 0;
        if (stop_asked) return {};

        metrics["positions_own"] = mine.samples.size();
        Positions<G> made = std::exchange(mine, {});
        while (made.samples.size() < wanted) {
            const File file = next();
            made.add(file.positions.samples, file.positions.epochs);
            Metrics theirs = file.metrics;
            std::erase_if(theirs, [](const auto& m) { return m.first.ends_with("_seconds"); });
            add(metrics, theirs);
        }
        double age = 0, most = 0;
        for (int e : made.epochs) age += std::max(epoch - 1 - e, 0), most = std::max<double>(most, epoch - 1 - e);
        metrics["weights_lag"] = age / made.epochs.size(), metrics["weights_lag_max"] = most;
        metrics["backlog_positions"] = waiting;
        const double dropped = metrics["dropped_positions"] += 0;
        metrics["dropped_shards"] += 0;
        metrics["dropped_share"] = dropped / (dropped + made.samples.size());
        count_fleet();
        return std::move(made.samples);
    }

    void saved() {  // the files taken so far are in a save: they can go
        std::error_code gone;
        char file[16];
        for (auto& [name, actor] : actors)
            while (actor.covered < actor.taken)
                snprintf(file, sizeof file, "/%06d", ++actor.covered), std::filesystem::remove(folder + "/" + name + file, gone);
    }
    // Which files were taken, so that a run which goes on takes each once, and what was played here
    void keep(StateFile& file) {
        std::string taken;
        for (const auto& [name, actor] : actors)
            if (actor.taken) taken += std::to_string(actor.taken) + " " + name + "\n";
        file.text("the last file taken of each actor", taken);
        size_t count = mine.samples.size();
        file("positions played here", &count, 1);
        mine.samples.resize(count), mine.epochs.resize(count);
        file("them", mine.samples.data(), count), file("their epochs", mine.epochs.data(), count);
        if (file.saving) return;
        std::istringstream lines(taken);
        int number;
        for (std::string name; lines >> number && std::getline(lines >> std::ws, name);)
            actors[name].taken = actors[name].covered = actors[name].read = number;
    }

  private:
    struct File {
        int number, epoch;
        Positions<G> positions;
        Metrics metrics;
    };
    struct Actor {
        int read = 0, taken = 0, covered = 0;  // the last file read, used or dropped, and in a save
        std::deque<File> files;                // read and not taken
        double heard = -INFINITY;              // from it
        int awaited = 0;                       // a file that wasn't whole or wasn't there, and since when
        double since = 0;
        // since the last epoch: evaluations, positions, seconds and those spent waiting for the GPU; games that
        // ended, and CPU time, of which the solving of their outcomes is a part
        double evaluations = 0, made = 0, seconds = 0, waited = 0, games = 0, cpu = 0, solving = 0;
        double unsolved = 0, unsolved_before = 0, gpu_evals_per_s = 0;
        double evals_per_s = 0, samples_per_s = 0, wait = 0, cores = 0;
    };

    // Reads what has arrived, removes what a save covers, and drops what is too much or too old
    void look(const RunSettings& s, int newest) {
        std::error_code gone;  // a file or folder may be
        for (const auto& entry : std::filesystem::directory_iterator(folder, gone)) {
            Actor& actor = actors[entry.path().filename()];
            std::map<int, std::string> files;  // in their order
            for (const auto& file : std::filesystem::directory_iterator(entry.path(), gone)) {
                const std::string name = file.path().filename();
                int number = 0;
                const auto [end, error] = std::from_chars(name.data(), name.data() + name.size(), number);
                if (error == std::errc() && end == name.data() + name.size()) files[number] = file.path();
            }
            for (const auto& [number, path] : files)
                if (number <= actor.covered) std::filesystem::remove(path, gone);
                else if (number > actor.read) {
                    // files that travel can arrive in another order: the later ones wait for a missing one too
                    if (const int missing = number - actor.read - 1) {
                        if (!given_up(actor, actor.read + 1)) break;
                        printf("%d files of %s before %s never came\n", missing, entry.path().c_str(), path.c_str());
                        metrics["dropped_shards"] += missing, actor.read = number - 1;
                    }
                    if (!read(actor, number, path)) break;
                }
        }
        // The learner can't use more than it has time to train on. Two epochs' worth may wait, and more while it
        // is no older than two epochs, as after a learner lost some. Nothing is taken that is older than the
        // replay buffer reaches back
        int files = 0, positions = 0;
        while (Actor* actor = oldest()) {
            const int age = newest - actor->files.front().epoch;
            if (age <= most_epochs(s) && (age <= 2 || waiting <= 2 * size_t(s.positions))) break;
            files++, positions += next().positions.samples.size();
        }
        if (positions) printf("%d files with %d positions dropped: more than can be trained on, or too old\n", files, positions);
        metrics["dropped_positions"] += positions, metrics["dropped_shards"] += positions ? files : 0;
    }
    static int most_epochs(const RunSettings& s) { return std::max(1, s.buffer / s.positions); }  // the oldest used
    bool given_up(Actor& actor, int number) {  // a file that isn't whole or isn't there, after a while
        if (std::exchange(actor.awaited, number) != number) actor.since = seconds_now();
        return seconds_now() - actor.since >= patience;
    }
    bool read(Actor& actor, int number, const std::string& path) {  // false if it is to be tried again
        const std::optional<Parcel> file = Parcel::read(path);
        if (!file && !given_up(actor, number)) return false;
        actor.read = number, actor.heard = seconds_now();
        try {
            if (!file) throw std::runtime_error("it isn't whole");
            File good{number, int(file->number("epoch")), Positions<G>(*file), {}};
            for (const auto& [name, value] : file->lines)
                if (name != "layout" && name != "epoch" && name != "positions" && name != "seconds")
                    good.metrics[name] = file->number(name);
            actor.evaluations += good.metrics["positions_evaluated"], actor.made += good.positions.samples.size();
            actor.seconds += file->number("seconds"), actor.waited += good.metrics["gpu_wait_seconds"];
            actor.games += good.metrics["games_finished"], actor.cpu += good.metrics["cpu_seconds"];
            actor.solving += good.metrics["solve_cpu_seconds"], actor.unsolved = good.metrics["games_unsolved"];
            actor.gpu_evals_per_s = good.metrics["gpu_evals_per_s"];
            good.metrics.erase("gpu_evals_per_s"), good.metrics.erase("games_unsolved");  // no sums
            waiting += good.positions.samples.size();
            actor.files.push_back(std::move(good));
        } catch (const std::exception& e) {
            printf("%s is refused: %s\n", path.c_str(), e.what());
            metrics["dropped_shards"]++;
            if (file && file->lines.count("positions"))
                metrics["dropped_positions"] += std::max(0, atoi(file->lines.at("positions").c_str()));
        }
        return true;
    }
    // The actor whose next file is from the earliest epoch, or null. An actor's own files stay in their order
    Actor* oldest() {
        Actor* first = nullptr;
        for (auto& [name, actor] : actors)
            if (!actor.files.empty() && (!first || actor.files.front().epoch < first->files.front().epoch)) first = &actor;
        return first;
    }
    File next() {
        Actor& actor = *oldest();
        File file = std::move(actor.files.front());
        actor.files.pop_front();
        actor.taken = file.number, waiting -= file.positions.samples.size();
        return file;
    }

    void count_fleet() {
        const double now = seconds_now();
        std::string rows = "actor                evaluations/s  positions/s  waiting for the GPU  cores needed  games unsolved\n";
        double count = 0, evals = 0, samples = 0, unsolved = 0, cores = 0, with_cores = 0;
        for (auto& [name, a] : actors) {
            if (a.seconds > 0)
                a.evals_per_s = a.evaluations / a.seconds, a.samples_per_s = a.made / a.seconds, a.wait = a.waited / a.seconds;
            // its CPU time, with what it would have taken not to fall behind, at the GPU's full speed. And the two
            // threads that Threads keeps free of long jobs, which are idle most of the time
            if (a.evaluations > 0 && a.gpu_evals_per_s > 0)
                a.cores = 2 + a.gpu_evals_per_s / a.evaluations *
                                  (a.cpu + (a.unsolved - a.unsolved_before) * a.solving / std::max(1., a.games));
            a.unsolved_before = a.unsolved;
            a.evaluations = a.made = a.seconds = a.waited = a.games = a.cpu = a.solving = 0;
            if (now - a.heard > patience) continue;
            count++, evals += a.evals_per_s, samples += a.samples_per_s, unsolved += a.unsolved;
            if (a.cores > 0) cores += a.cores, with_cores++;
            char row[256];
            snprintf(row, sizeof row, "%-20s %13.0f %12.0f %19.0f%% %13.1f %15.0f\n", name.c_str(), a.evals_per_s, a.samples_per_s,
                     100 * a.wait, a.cores, a.unsolved);
            rows += row;
        }
        metrics["fleet_actors"] = count, metrics["fleet_evals_per_s"] = evals, metrics["fleet_samples_per_s"] = samples;
        if (count) metrics["games_unsolved"] = unsolved / count;
        if (with_cores) metrics["fleet_cores_needed"] = cores / with_cores;
        replace_file(table, rows);
    }

    const std::string folder, table;
    std::map<std::string, Actor> actors;
    size_t waiting = 0;  // positions in files read and not taken
    Positions<G> mine;   // played here, for the next epoch
};

inline void send_network(const std::string& run, int epoch, const std::string& settings, const std::vector<Tensor>& weights,
                         bool finished) {
    Parcel file{{{"epoch", std::to_string(epoch)}, {"finished", finished ? "1" : "0"}}, weights_file(weights)};
    std::istringstream lines(settings);
    for (std::string line; std::getline(lines, line);) {
        const size_t space = line.find(' ');
        file.lines[line.substr(0, space)] = line.substr(space + 1);
    }
    file.write(run + "/play/network");
}

// An actor: plays for the run in directory `run` until that is over or a stop is asked for. `settings` has
// the game's defaults and `flags` what the command line gave, which can only be what suits the machine
template <GameLike G, NetworkLike<G> N, class H, class Source, class Speed, class S>
void act(const std::string& run, S settings, std::string flags, std::set<std::string> given) {
    constexpr double EVERY = 10, GONE = 3600;  // seconds: a file at least, and without another network
    const std::string path = run + "/play/network";
    for (const std::string& name : given)
        if (name != "games" && name != "play_batch" && name != "seed")
            throw std::runtime_error(name + " can't be given: an actor has its settings from the run, but for games, "
                                            "play_batch and seed");
    std::random_device chance;
    char name[16];
    snprintf(name, sizeof name, "%08x", chance());  // another one each time, so that no two write the same files
    const std::string folder = run + "/play/positions/" + name;

    double heard = seconds_now();
    std::string newest;  // the first line of the network it has
    auto another_network = [&]() -> std::optional<Parcel> {
        char line[64] = {};
        if (FILE* f = fopen(path.c_str(), "rb")) (void)!fgets(line, sizeof line, f), fclose(f);
        std::optional<Parcel> network;
        if (*line && line != newest && (network = Parcel::read(path))) newest = line, heard = seconds_now();
        if (seconds_now() - heard > GONE) throw std::runtime_error("no other network in an hour: is " + run + " still training?");
        return network;
    };
    printf("actor %s waits for the network of %s\n", name, run.c_str());
    std::optional<Parcel> network;
    while (!stop_asked && !(network = another_network())) usleep(100'000);

    const int size = size_of(N::params());
    const std::vector<Param> in_files = file_tensors(N::params(), N::STATISTICS);
    real_t* weights = device<real_t>(size);
    const Statistics statistics{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
    std::unique_ptr<Source> source;
    Positions<G> made;
    Metrics metrics;
    int written = 0, epoch = 0;
    double last = seconds_now(), gpu_evals_per_s = 0;  // by its start-up timing
    size_t most = 1;  // positions in a file

    auto write = [&](bool all) {
        while (all || made.samples.size() >= most) {
            const double now = seconds_now();
            char file[16];
            snprintf(file, sizeof file, "/%06d", ++written);
            std::filesystem::create_directories(folder);
            if (gpu_evals_per_s) metrics["gpu_evals_per_s"] = gpu_evals_per_s;
            made.write(folder + file, std::min(made.samples.size(), most), epoch, now - last, metrics);
            metrics.clear(), last = now, all &= !made.samples.empty();
        }
    };
    while (!stop_asked) {
        if (network) {
            if (network->number("finished")) break;
            if (source && metrics["positions_evaluated"]) write(true);  // what it played with the last one
            epoch = int(network->number("epoch"));
            std::string text;
            for (const auto& [name, value] : network->lines)
                if (name != "epoch" && name != "finished") text += name + " " + value + "\n";
            settings = settings.changed(text, false).changed(flags, false);
            if (!source) {
                // Games in progress are what makes positions old by the time they arrive, so only the two
                // batches that the search needs
                const int games = settings.selfplay.games;
                if constexpr (!std::is_void_v<Speed>) {
                    for (const Size& size : settings.sizes) given.insert(size.name);  // for training
                    settings.selfplay.games = 1 << 20;
                    gpu_evals_per_s = choose_sizes(settings, given, Speed());
                }
#ifndef __CUDACC__
                // a larger batch makes a CPU no faster, and the positions older
                if (!given.count("play_batch")) settings.selfplay.play_batch = std::min(settings.selfplay.play_batch, 8 * cpus());
#endif
                const int batch = settings.selfplay.play_batch;
                settings.selfplay.games = given.count("games") ? games : std::min(games, 2 * batch);
                flags += "play_batch " + std::to_string(batch) + "\ngames " + std::to_string(settings.selfplay.games) + "\n";
                settings.place_sizes();
                source = std::make_unique<Source>(settings.selfplay, value_head(H{}),
                                                  given.count("seed") ? settings.seed : uint64_t(chance()) << 32 | chance());
            }
            const std::vector<real_t> all = from_tensors(tensors_of(network->data, path), path, in_files);
            to_device(weights, all.data(), size);
            to_device(statistics.mean, &all[size], N::STATISTICS), to_device(statistics.var, &all[size + N::STATISTICS], N::STATISTICS);
            source->settings = settings.selfplay, source->choice = settings.choice, source->endgame = settings.endgame;
            source->set_network(weights, statistics), source->epoch = epoch;
            most = std::max(1, settings.positions / 16);
            printf("actor %s plays with the network after epoch %d\n", name, epoch);
        }
        const double until = std::min(seconds_now() + 1, last + EVERY);
        made.add(source->go_on([&] {
            return stop_asked || made.samples.size() + source->made >= most || seconds_now() > until;
        }), source->epochs);
        add(metrics, source->metrics);
        write(seconds_now() - last > EVERY);
        network = another_network();
    }
    if (source) write(true);
    printf("actor %s has ended: %s\n", name, stop_asked ? "stopped" : "the run is over");
}

// precision: cpu
// Training with actors on other machines. First the learner alone, with files made here by the format in
// exchange.h, not by the program's own code; then the toy's real program, as several processes that are
// killed, damaged, doubled and changed on the way.
#include <fcntl.h>
#include <sys/wait.h>

#define main toy_main  // this program is the toy's too, if it is given arguments
#include "toy/train.cu"
#undef main
#include "toy/random_play.cuh"

namespace fs = std::filesystem;

namespace {
int failed = 0;
void check(const std::string& what, bool ok, const std::string& found = "") {
    failed += !ok;
    printf("%-84s %s %s\n", what.c_str(), ok ? "ok" : "FAILED", ok ? "" : found.c_str());
}

fs::path root;

// zlib's CRC-32, a bit at a time
uint32_t plain_crc(const std::string& data) {
    uint32_t crc = 0xffffffff;
    for (uint8_t byte : data)
        for (int bit = 0; bit < 8; bit++) crc = (crc ^ byte >> bit) & 1 ? crc >> 1 ^ 0xedb88320 : crc >> 1;
    return ~crc;
}

struct Fields {  // a position as exchange.h lays it out: 4 bytes pad `legal`
    uint8_t piles[2] = {3, 1}, spare[2] = {};
    float policy[6] = {0, 0.75f, 0, 0.25f, 0, 0};
    uint8_t legal[4] = {0b001111, 0, 0, 0};
    float result = 1, search_value = NAN, id = 0;
};
const std::string LAYOUT = "input 0 2, policy 4 24, legal 28 1, moves_to_outcome 29 1, picked 30 1, result 32 4, search_value 36 4, labels 40 4, size 44";

struct Made {  // what an actor sends
    int count = 256, epoch = -1, searched = -1;
    std::string layout = LAYOUT, more = "";
    std::function<void(Fields&)> spoil = nullptr;  // the 8th position
};
int ids = 0;  // of all positions made, each its label
std::string text_of(const Made& m) {
    std::string rest = "layout " + m.layout + "\nepoch " + std::to_string(m.epoch) + "\npositions " +
                       std::to_string(m.count) + "\nseconds 2\n" + m.more + "\n";
    std::vector<int32_t> epochs(m.count, m.searched);
    for (int i = 0; i < m.count; i++) {
        Fields f;
        f.id = ++ids;
        if (i == 7 && m.spoil) m.spoil(f);
        rest.append(reinterpret_cast<const char*>(&f), sizeof f);
    }
    rest.append(reinterpret_cast<const char*>(epochs.data()), 4 * m.count);
    return std::to_string(rest.size()) + " " + std::to_string(plain_crc(rest)) + "\n" + rest;
}
void send_text(const fs::path& run, const std::string& actor, int number, const std::string& text) {
    char name[16];
    snprintf(name, sizeof name, "%06d", number);
    fs::create_directories(run / "play/positions" / actor);
    replace_file(run / "play/positions" / actor / name, text);
}
void send(const fs::path& run, const std::string& actor, int number, const Made& made) {
    send_text(run, actor, number, text_of(made));
}

// The learner in this program, with random play in the place of self-play
std::vector<std::vector<int>> taken;                 // the ids of each epoch's positions, below 0 for those played here
std::function<void(int epoch)> after;                // each epoch
std::function<void()> while_waiting;                 // each time the learner looks for files and has too few
int played = 0;                                      // here
int64_t stop_at = INT64_MAX;                         // positions played here in one go: then comes a signal
int old = 0;                                         // of the next ones, so many are said to be of epoch -9
struct Learns : RandomPlay {
    using RandomPlay::RandomPlay;
    template <class Pause>
    std::vector<Sample<Nim>> go_on(const Pause& pause) {
        if (while_waiting) while_waiting();
        std::vector<Sample<Nim>> more = RandomPlay::go_on([&] {
            if (this->made >= stop_at) raise(SIGTERM), stop_at = INT64_MAX;
            return pause();
        });
        for (auto& s : more) s.labels[0] = -++played;
        for (int& epoch : this->epochs)
            if (old) epoch = -9, old--;
        return more;
    }
};
// `positions` an epoch are 512. False if it fails
bool learn(const fs::path& run_in, std::vector<std::string> flags) {
    flags.insert(flags.begin(), {"distributed_test", "--dir", run_in, "--distributed", "1"});
    std::vector<char*> argv;
    for (std::string& f : flags) argv.push_back(f.data());
    auto own = [](const EpochEnd<Nim>& end, Metrics&) {
        taken.emplace_back();
        for (const auto& s : end.made) taken.back().push_back(int(s.labels[0]));
        if (after) after(end.epoch);
    };
    RunSettings defaults;
    defaults.save_every = 2, defaults.positions = 512, defaults.trainer.batch = 128, defaults.passes = 2;
    defaults.buffer = 4096, defaults.statistics_batches = 1, defaults.max_gpu_idle = 1;
    taken.clear();
    return !run<Game, GameNetwork, GameHeads, ByTemperature, NoEndgame, Learns, void>(argv.size(), argv.data(), defaults, own);
}
void forget() { after = nullptr, while_waiting = nullptr, RandomPlay::idle = true, ids = played = 0; }

std::vector<int> from_to(int first, int last) {
    std::vector<int> all;
    for (int i = first; i <= last; i++) all.push_back(i);
    return all;
}
std::vector<std::string> rows_of(const fs::path& run) {
    std::vector<std::string> rows;
    std::istringstream in(read_file(run / "metrics.jsonl"));
    for (std::string row; std::getline(in, row);) rows.push_back(row);
    return rows;
}
double field(const std::string& row, const std::string& name) {
    const size_t at = row.find("\"" + name + "\": ");
    return at == std::string::npos ? NAN : atof(&row[at + name.size() + 4]);
}
int files_in(const fs::path& folder) {
    return fs::exists(folder) ? int(std::distance(fs::directory_iterator(folder), fs::directory_iterator())) : 0;
}

void check_format() {
    const fs::path run = root / "format";
    check("the layout is the documented one", Positions<Nim>::layout() == LAYOUT, Positions<Nim>::layout());
    auto refusal = [&](const Made& made) -> std::string {
        send(run, "x", 1, made);
        const auto file = Parcel::read(run / "play/positions/x/000001");
        if (!file) return "not whole";
        try {
            const Positions<Nim> p(*file);
            if (!made.count) return p.samples.empty() ? "" : "misread";
            return p.samples.size() == size_t(made.count) && p.samples[9].labels[0] == ids - made.count + 10 &&
                           p.samples[9].policy[3] == 0.25f && p.epochs.back() == made.searched
                       ? "" : "misread";
        } catch (const std::exception& e) {
            return e.what();
        }
    };
    check("a file by the format is read", refusal({.searched = 3}).empty(), refusal({.searched = 3}));
    check("one without positions too", refusal({.count = 0}).empty(), refusal({.count = 0}));
    const std::vector<std::pair<std::string, Made>> wrong = {
        {"laid out", {.layout = "input 0 2, size 8"}},
        {"position 7 has a policy that sums to 1.5", {.spoil = [](Fields& f) { f.policy[0] = 0.5f; }}},
        {"position 7 has a policy of nan", {.spoil = [](Fields& f) { f.policy[0] = NAN; }}},
        {"position 7 has a policy of -0.25", {.spoil = [](Fields& f) { f.policy[0] = 0.5f, f.policy[2] = -0.25f; }}},
        {"move 4, which isn't legal", {.spoil = [](Fields& f) { std::swap(f.policy[3], f.policy[4]); }}},
        {"a result of 3", {.spoil = [](Fields& f) { f.result = 3; }}},
        {"a search_value of inf", {.spoil = [](Fields& f) { f.search_value = INFINITY; }}},
        {"a label", {.spoil = [](Fields& f) { f.id = INFINITY; }}},
    };
    for (const auto& [why, made] : wrong) check("refused: " + why, refusal(made).find(why) != std::string::npos, refusal(made));
    std::string text = text_of({});
    const std::string whole = text;
    send_text(run, "x", 1, text.substr(0, text.size() - 1));
    bool torn = !Parcel::read(run / "play/positions/x/000001");
    text[text.size() / 2] ^= 1, send_text(run, "x", 1, text), torn &= !Parcel::read(run / "play/positions/x/000001");
    send_text(run, "x", 1, std::string(whole.size(), '\0')), torn &= !Parcel::read(run / "play/positions/x/000001");
    check("one cut short, with a bit changed or all zeros isn't whole", torn);
}

// Three epochs of two files each, all there from the start
void check_taking() {
    forget();
    const fs::path run = root / "taking";
    const std::string counts = "positions_evaluated 1000\ngames_finished 10\ngame_length 4\ngpu_wait_seconds 1\n";
    const int x[] = {-1, -1, 0}, y[] = {-1, 0, 0};
    for (int i = 0; i < 3; i++) send(run, "x", i + 1, {.epoch = x[i], .searched = x[i], .more = counts});
    for (int i = 0; i < 3; i++) send(run, "y", i + 1, {.epoch = y[i], .searched = y[i], .more = i ? "" : "games_finished 30\ngame_length 8\n"});
    replace_file(run / "add", "dollars_spent 1.25\n");
    check("a run on files alone", learn(run, {"--epochs", "3"}));
    std::vector<int> first = from_to(1, 512), second = from_to(769, 1024), third = from_to(1025, 1536);
    for (int i : from_to(513, 768)) second.push_back(i);
    check("the earliest epoch's come first, each actor's in their order, and each once",
          taken == std::vector{first, second, third});
    const std::vector<std::string> rows = rows_of(run);
    if (rows.size() != 3) return check("three rows of metrics", false);
    check("weights_lag and weights_lag_max", field(rows[0], "weights_lag") == 0 && field(rows[1], "weights_lag") == 0.5 &&
          field(rows[1], "weights_lag_max") == 1, rows[1]);
    check("backlog_positions", field(rows[0], "backlog_positions") == 1024 && field(rows[2], "backlog_positions") == 0);
    check("fleet_actors, _evals_per_s, _samples_per_s", field(rows[0], "fleet_actors") == 2 &&
          field(rows[0], "fleet_evals_per_s") == 500 && field(rows[0], "fleet_samples_per_s") == 256, rows[0]);
    check("passes, and none dropped or played here", field(rows[1], "passes_per_position_epoch") == 2 &&
          field(rows[1], "dropped_positions") == 0 && field(rows[1], "positions_own") == 0);
    check("games are counted, and their length is averaged by them", field(rows[1], "games_finished") == 40 &&
          field(rows[1], "game_length") == 7, rows[1]);
    check("numbers in `add` are in the metrics", field(rows[2], "dollars_spent") == 1.25);
    check("files in a save are gone", files_in(run / "play/positions/x") + files_in(run / "play/positions/y") == 0);
    const auto network = Parcel::read(run / "play/network");
    check("the actors are told that it is over", network && network->number("finished") == 1 && network->number("epoch") == 2);
}

// What the metrics say of the CPUs that an actor needs
void check_cores() {
    forget();
    const fs::path run = root / "cores";
    // an actor's CPU works for 8 s for each of its GPU's. It falls behind by 20 games in the first epoch, of
    // 0.05 s of solving each, which is 1 s more. Then no more, but it works for 10 s.
    // Two cores more are for the searches
    const std::string work = "positions_evaluated 1000\ngames_finished 10\nsolve_cpu_seconds 0.5\n"
                             "gpu_busy_seconds 0.5\ngames_unsolved 20\n";
    auto two = [&](int epoch) { for (int i : {3, 4}) send(run, "x", 2 * epoch + i, {.epoch = epoch, .more = work + (epoch < 0 ? "cpu_seconds 4\n" : "cpu_seconds 5\n")}); };
    two(-1), after = two;
    send(run, "y", 1, {.epoch = -1, .more = "games_unsolved 40\n"});  // it says no more
    check("a run with an actor that solves", learn(run, {"--epochs", "2"}));
    const std::vector<std::string> rows = rows_of(run);
    if (rows.size() != 2) return check("two rows of metrics", false);
    check("fleet_cores_needed, also while it falls behind", fabs(field(rows[0], "fleet_cores_needed") - 11) < 1e-6 &&
          fabs(field(rows[1], "fleet_cores_needed") - 12) < 1e-6, rows[0]);
    check("games_unsolved", field(rows[0], "games_unsolved") == 30 && field(rows[1], "games_unsolved") == 30, rows[1]);
    Metrics two_calls{{"games_unsolved", 5}};
    add(two_calls, {{"games_unsolved", 3}});
    check("of two calls the last counts", two_calls["games_unsolved"] == 3);
}

// An actor whose GPU stands still ends the run, but not while others are on their way, nor one that is seen to
void check_starved() {
    auto epochs = [](const std::string& name, const std::string& more, bool awaited) {
        forget();
        const fs::path run = root / name;
        auto two = [&](int epoch) {
            send(run, "x", epoch + 2, {.epoch = epoch, .more = "cpus 4\ngpu_busy_seconds 1.6\n" + more});
            send(run, "y", epoch + 2, {.epoch = epoch, .more = "cpus 4\ngpu_busy_seconds 2\n"});
        };
        two(-1), after = two;
        if (awaited) replace_file(run / "play/awaited", "");
        learn(run, {"--epochs", "6", "--max-gpu-idle", "0.1"});
        return int(rows_of(run).size());
    };
    check("it ends the run after three epochs, and the first", epochs("starved", "", false) == 4);
    const std::string status = read_file(root / "starved/status");
    check("the status says who it was", status.find("x's GPU had nothing to do for 20.0%") != std::string::npos, status);
    const auto network = Parcel::read(root / "starved/play/network");
    check("the actors are told", network && network->number("finished") == 1);
    check("play/actors has its idle share", read_file(root / "starved/play/actors").find("20.0%") != std::string::npos);
    const std::string last = rows_of(root / "starved").back();
    check("fleet_gpu_idle_share and _max", fabs(field(last, "fleet_gpu_idle_share") - 0.1) < 1e-6 &&
          fabs(field(last, "fleet_gpu_idle_share_max") - 0.2) < 1e-6, last);
#ifndef __CUDACC__  // where the learner's own GPU has too little to do
    check("not while others are awaited", epochs("awaited", "", true) == 6);
    check("nor if its own limit is higher", epochs("seen-to", "max_gpu_idle 1\n", false) == 6);
#endif
}

// The learner crashes in epoch 3, after the save at 2, and goes on
void check_going_on() {
    forget();
    const fs::path run = root / "crash";
    int sent = 0;
    while_waiting = [&] { send(run, "x", ++sent, {.count = 512, .epoch = 50, .searched = 50}); };
    after = [&](int epoch) {
        if (epoch == 3) throw std::runtime_error("made to crash");
    };
    check("it crashes", !learn(run, {"--epochs", "6"}) && taken.size() == 4);
    check("only the files in the save are gone", files_in(run / "play/positions/x") == 2 && sent == 4);
    const std::vector<std::vector<int>> before = taken;
    // one comes back, as a file whose deletion came to nothing
    ids = 0, send(run, "x", 1, {.count = 512}), ids = 2048;
    after = nullptr;
    check("and goes on", learn(run, {}) && taken.size() == 4);
    check("the files since the save come again, those before never",
          taken.size() == 4 && taken[0] == before[2] && taken[1] == before[3] && taken[2] == from_to(2049, 2560));
    check("also with files of epochs that it lost", rows_of(run).size() == 6 && field(rows_of(run)[2], "weights_lag") == 0);
}

// Stopped while it plays itself: what it had played is used later
void check_stop() {
    forget();
    const fs::path run = root / "stop";
    RandomPlay::idle = false;
    after = [](int) { stop_at = 5000; };
    check("it stops", learn(run, {"--epochs", "3", "--positions", "20000", "--buffer", "60000"}));
    const size_t used = taken.empty() ? 0 : taken[0].size();
    const std::string status = read_file(run / "status");
    const int by_then = played;
    after = nullptr;
    check("and goes on", learn(run, {}));
    std::vector<int> all;
    for (const auto& epoch : taken) all.insert(all.end(), epoch.begin(), epoch.end());
    std::sort(all.begin(), all.end(), std::greater<>());
    bool each = status.starts_with("stopped") && by_then > int(used) && all.size() == played - used;
    for (size_t i = 0; each && i < all.size(); i++) each = all[i] == -int(used + i + 1);
    check("each position played here is used once", each, status + " " + std::to_string(by_then) + " " + std::to_string(used));
}

void check_damage() {
    forget();
    Actors<Nim>::patience = 0.3;
    const fs::path run = root / "damage";
    const std::string late = text_of({}), torn = text_of({});  // 1 to 256, and 257 to 512 which never comes whole
    send_text(run, "x", 1, late.substr(0, 999)), send(run, "x", 2, {}), send_text(run, "x", 3, torn.substr(0, 999));
    send(run, "x", 4, {}), send(run, "y", 1, {}), send(run, "z", 1, {.layout = "another"});
    int looks = 0;
    while_waiting = [&] { looks++ ? void() : send_text(run, "x", 1, late); };
    check("a run with damaged files", learn(run, {"--epochs", "2"}));
    // the first ids are 513 in x's second file, 769 in its fourth, 1025 in y's and 1281 in z's
    check("a file is taken once it is whole, before the actor's later ones",
          taken.size() == 2 && taken[0].size() == 512 && taken[0][0] == 1 && taken[0][256] == 513);
    double files = 0, positions = 0;
    std::set<int> used;
    for (const std::string& row : rows_of(run)) files += field(row, "dropped_shards"), positions += field(row, "dropped_positions");
    for (const auto& epoch : taken) used.insert(epoch.begin(), epoch.end());
    check("those that never are, or that no program of this game wrote, are counted", files == 2 && positions == 256 &&
          !used.count(257) && !used.count(1281), std::to_string(files) + " " + std::to_string(positions));
    Actors<Nim>::patience = 60;
}

// Files that travel may arrive in another order, or not at all
void check_gaps() {
    forget();
    Actors<Nim>::patience = 0.3;
    const fs::path run = root / "gaps";
    send(run, "x", 1, {}), send(run, "x", 3, {}), send(run, "y", 2, {});
    int looks = 0;
    while_waiting = [&] { looks++ ? void() : send(run, "x", 2, {}); };
    check("a run with files missing", learn(run, {"--epochs", "2"}));
    std::vector<int> first = from_to(1, 256), second = from_to(257, 768);
    for (int i : from_to(769, 1024)) first.push_back(i);
    check("the later ones wait for a missing file, but not for ever", taken == std::vector{first, second});
    check("one that never comes is counted", field(rows_of(run)[1], "dropped_shards") == 1);
}

// The learner's own games go on where they were when it last had to wait
void check_old_games() {
    forget();
    const fs::path run = root / "old";
    RandomPlay::idle = false;
    after = [](int epoch) { old = epoch == 1 ? 100 : 0; };  // the buffer reaches back 8 epochs
    check("a learner that plays alone", learn(run, {"--epochs", "4"}));
    check("what it played too long ago isn't used", taken.size() == 4 && taken[1].back() - 101 == taken[2][0] &&
          field(rows_of(run)[2], "dropped_positions") == 100 && field(rows_of(run)[3], "dropped_positions") == 0);
}

void check_dropping() {
    forget();
    const fs::path run = root / "dropping";
    for (int i = 1; i <= 20; i++) send(run, "x", i, {});
    after = [&](int epoch) {
        if (epoch == 9) send(run, "late", 1, {.epoch = 0}), send(run, "late", 2, {.epoch = 1});
        if (epoch == 9) send(run, "late", 3, {.epoch = 9});
    };
    int sent = 20;
    while_waiting = [&] { send(run, "x", ++sent, {.count = 512, .epoch = 1000}); };
    check("a run with too many positions", learn(run, {"--epochs", "11"}));
    const std::vector<std::string> rows = rows_of(run);
    if (rows.size() != 11) return check("eleven rows of metrics", false);
    // from epoch 3 on they are over two epochs old, and 2 x 512 may wait: of the 3584 left 2560 go
    check("none are dropped in the first two epochs", field(rows[2], "dropped_positions") == 0);
    check("then all but two epochs' worth, the oldest", field(rows[3], "dropped_positions") == 2560 &&
          field(rows[3], "dropped_shards") == 10 && taken[3] == from_to(6 * 256 + 2561, 6 * 256 + 2561 + 511), rows[3]);
    check("dropped_share", fabs(field(rows[3], "dropped_share") - 2560. / 3072) < 1e-6);
    // the buffer holds 8 epochs: at epoch 10 the newest network is from 9, and one from 1 can still come
    check("and what is older than the buffer reaches back", field(rows[10], "dropped_positions") == 256, rows[10]);
}

// Processes: the toy's own program, which this one is too

pid_t start(std::vector<std::string> args, const fs::path& log, int cpu, int cpus) {
    args.insert(args.begin(), "toy");
    const pid_t child = fork();
    if (child) return child;
    cpu_set_t set;
    CPU_ZERO(&set);
    const int all = sysconf(_SC_NPROCESSORS_ONLN);
    for (int i = 0; i < cpus; i++) CPU_SET((getppid() * 5 + cpu + i) % all, &set);  // not where the other tests are
    sched_setaffinity(0, sizeof set, &set);
    dup2(open(log.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0644), 1), dup2(1, 2);
    std::vector<char*> argv;
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);
    execv("/proc/self/exe", argv.data());
    _exit(127);
}
int end_of(pid_t child) {  // its exit status, -signal if one ended it
    int status = 0;
    waitpid(child, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -WTERMSIG(status);
}
bool until(const std::function<bool()>& happens, double seconds = 20) {
    for (const double end = seconds_now() + seconds; seconds_now() < end; usleep(2000))
        if (happens()) return true;
    return false;
}

// It plays alone, then others play for it, then not: each time it was stopped and started with other flags
void check_changing() {
    forget();
    const fs::path run = root / "changing";
    RandomPlay::idle = false;
    check("a run that plays alone", learn(run, {"--epochs", "2", "--distributed", "0"}));
    for (int i = 1; i <= 2; i++) send(run, "x", i, {.epoch = 1, .searched = 1});
    check("goes on with others", learn(run, {"--epochs", "3"}) && taken.size() == 1 && taken[0] == from_to(1, 512));
    check("and alone again", learn(run, {"--epochs", "4", "--distributed", "0"}) && rows_of(run).size() == 4 &&
          field(rows_of(run)[3], "buffer_samples") > 3 * 512);
    const fs::path games = root / "games", log = root / "games.log";
    const std::vector<std::string> flags = {"--dir", games, "--positions", "256", "--epochs"};
    auto more = [&](const std::string& epochs, const std::string& count) {
        std::vector<std::string> all = flags;
        all.insert(all.end(), {epochs, "--games", count});
        return end_of(start(all, log, 6, 1)) == 0;
    };
    check("a run goes on with fewer games at a time, or more", more("1", "64") && more("2", "16") && more("3", "80") &&
          rows_of(games).size() == 3, read_file(log));
}

void check_actor() {
    const fs::path run = root / "actor", folder = run / "play/positions";
    fs::create_directories(folder);
    Random random{1};
    std::vector<real_t> all = initial_weights(GameNetwork::params(), random);
    all.resize(all.size() + GameNetwork::STATISTICS), all.resize(all.size() + GameNetwork::STATISTICS, 1);
    const std::vector<Tensor> weights = to_tensors(all, file_tensors(GameNetwork::params(), GameNetwork::STATISTICS));
    auto network = [&](int epoch, const std::string& settings, bool finished) {
        send_network(run, epoch, "full_visits 8\nfast_visits 2\ngames 64\npositions 4096\n" + settings, weights, finished);
    };
    // the newest file of an actor: its epoch, and the share of moves that became positions
    auto last = [&](int epoch, double least, double most) {
        for (const auto& actor : fs::directory_iterator(folder)) {
            std::set<fs::path> files;
            for (const auto& file : fs::directory_iterator(actor)) if (!file.path().has_extension()) files.insert(file.path());
            if (files.size() < 2) return false;
            const auto file = Parcel::read(*std::prev(files.end()));
            if (!file || file->number("epoch") != epoch) return false;
            const Positions<Nim> p(*file);
            const double share = p.samples.size() / file->number("moves_played");
            if (p.samples.size() > 256 || share < least || share > most) return false;
            if (*std::max_element(p.epochs.begin(), p.epochs.end()) != epoch) return false;
        }
        return files_in(folder) == 2;
    };
    const pid_t a = start({"--play", run}, root / "actor.log", 0, 1), b = start({"--play", run}, root / "actor.log", 1, 1);
    usleep(20000);
    network(45, "full_share 0.25\n", false);  // after they started
    check("actors play by the network and the settings, each in a folder of its own", until([&] { return last(45, 0.1, 0.45); }));
    network(40, "full_share 1\n", false);
    check("one of an earlier epoch and other settings are taken", until([&] { return last(40, 0.8, 1.2); }));
    replace_file(run / "play/network", read_file(run / "play/network").substr(0, 500));
    auto files = [&] {
        int count = 0;
        for (const auto& actor : fs::directory_iterator(folder)) count += files_in(actor);
        return count;
    };
    const int by_then = files();
    check("one that isn't whole doesn't disturb them", until([&] { return files() > by_then + 20 && last(40, 0.8, 1.2); }));
    network(41, "full_share 1\n", true);
    check("they end with the run", end_of(a) == 0 && end_of(b) == 0, read_file(root / "actor.log"));
    check("one that comes later ends at once", end_of(start({"--play", run}, root / "actor.log", 0, 1)) == 0);
    check("settings of the run can't be given", end_of(start({"--play", run, "--full-visits", "3"}, root / "actor.log", 0, 1)) == 1);
}

void check_alone() {
    const fs::path run = root / "alone";
    check("on one machine it finishes", end_of(start({"--dir", run, "--epochs", "10"}, root / "alone.log", 5, 1)) == 0);
    const std::vector<std::string> rows = rows_of(run);
    const std::string end = rows.empty() ? "" : rows.back();
    check("and plays perfectly", field(end, "policy_right") == 1 && field(end, "value_right") == 1, end);
}

void check_together() {
    const fs::path run = root / "together", log = root / "together.log";
    auto published = [&](int epoch) {
        char name[32];
        snprintf(name, sizeof name, "weights/%06d.weights", epoch);
        return fs::exists(run / name);
    };
    const std::vector<std::string> learner = {"--dir", run, "--distributed", "1", "--epochs", "12", "--save-every", "3"};
    pid_t learns = start(learner, log, 0, 2);
    std::vector<pid_t> actors;
    for (int i = 0; i < 3; i++) actors.push_back(start({"--play", run}, root / "actors.log", 2 + i, 1));
    bool on_time = until([&] { return published(3); });
    kill(actors[0], SIGKILL), kill(actors[1], SIGTERM);
    send_text(run, "stranger", 1, "no positions at all"), send(run, "stranger", 2, {.layout = "another"});
    on_time &= until([&] { return published(6); });
    kill(learns, SIGKILL);
    check("the learner is killed, and an actor; another is stopped", end_of(learns) == -SIGKILL &&
          end_of(actors[0]) == -SIGKILL && end_of(actors[1]) == 0);
    replace_file(run / "live", "learning_rate 0.005\nfull_visits 24\n");
    learns = start(learner, log, 0, 2);
    actors[0] = start({"--play", run}, root / "actors.log", 2, 1);
    check("the learner goes on and finishes", on_time && end_of(learns) == 0, read_file(log).substr(0, 3000));
    check("the actors end with it", end_of(actors[0]) == 0 && end_of(actors[2]) == 0, read_file(root / "actors.log"));
    const std::vector<std::string> rows = rows_of(run);
    bool each = rows.size() == 12;
    double own = 0, made = 0, trained = 0;
    for (size_t e = 0; e < rows.size(); e++) {
        each &= field(rows[e], "step") == e && fabs(field(rows[e], "passes_per_position_epoch") - 8) < 1;
        own += field(rows[e], "positions_own"), made += field(rows[e], "positions_made");
        trained += field(rows[e], "positions_trained");
    }
    // on those that came beyond an epoch's number too, but for less than a batch at the end
    check("each epoch is there once, and trains 8 times on each position", each && fabs(trained - 8 * made) < 256,
          std::to_string(trained) + " " + std::to_string(made));
    check("most positions come from the actors", own < made / 2, std::to_string(own / made));
    const auto network = Parcel::read(run / "play/network");
    check("the change of settings reached them", network && network->number("full_visits") == 24);
    const std::string end = rows.empty() ? "" : rows.back();
    // to do so perfectly takes twice as long as alone: the games are by older networks
    check("it has learned to play", field(end, "policy_right") > 0.9 && field(end, "value_right") > 0.9, end);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) return toy_main(argc, argv);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    root = fs::temp_directory_path() / ("distributed_test." + std::to_string(getpid()));
    fs::create_directories(root);
    Actors<Nim>::pace = 0.01;
    // side by side, as they share nothing
    const double from = seconds_now();
    std::vector<pid_t> parts;
    for (auto part : {check_format, check_taking, check_cores, check_starved, check_going_on, check_stop, check_changing, check_damage, check_gaps, check_old_games,
                      check_dropping, check_actor, check_alone, check_together}) {
        parts.push_back(fork());
        if (parts.back()) continue;
        part();
        exit(failed);
    }
    for (const pid_t part : parts) {
        const int ended = end_of(part);
        failed += abs(ended);
        if (ended < 0) printf("a part was ended by signal %d\n", -ended);
    }
    fs::remove_all(root);
    if (failed) printf("%d checks FAILED\n", failed);
    else printf("all checks passed, in %.2f s\n", seconds_now() - from);
    return failed != 0;
}

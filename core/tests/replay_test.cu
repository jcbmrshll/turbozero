// The replay buffer, on positions that say which they are and how they were turned.
#include "../replay.cuh"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <set>

// Not a game to play: position `id`'s policy, legal moves, result and labels follow from its id,
// and symmetry i moves every action, and the labels, i places on
struct Wheel {
    struct State {};
    struct Input {
        int id, turned;
    };
    static constexpr int ACTIONS = 11, MAX_MOVES = 1, SYMMETRIES = 5, LABELS = 2;
    static State start(Random&) { return {}; }
    static bool over(const State&) { return true; }
    static int player(const State&) { return 0; }
    static bool legal(const State&, int) { return true; }
    static void play(State&, int) {}
    static float result(const State&, int) { return 0; }
    static Input input(const State&) { return {}; }
    static void labels(const State&, const State&, float*) {}
    HD static Input turn(const Input& x, int i) { return {x.id, x.turned + i}; }
    HD static int turn_action(int a, int i) { return (a + i) % ACTIONS; }
    HD static void turn_labels(const float* in, int i, float* out) { out[0] = in[i % 2], out[1] = in[1 - i % 2]; }

    static Sample<Wheel> sample(int id, int turned) {
        Sample<Wheel> s{};
        s.input = {id, turned};
        for (int a = 0; a < ACTIONS; a++) {
            const int to = turn_action(a, turned);
            s.policy[to] = id + a / 16.f;
            s.legal[to / 8] |= ((id >> a % 7 ^ a) & 1) << to % 8;
        }
        s.result = id % 3 - 1, s.search_value = id / 2.f;
        const float labels[] = {float(id), float(-id)};
        turn_labels(labels, turned, s.labels);
        return s;
    }
};

namespace {
constexpr int CAPACITY = 1000, COUNT = 300;
int failed = 0;
void report(const char* what, double off, double most) {
    const bool ok = off <= most;  // false for a NaN
    failed += !ok;
    printf("%-60s %.2e, at most %.0e%s\n", what, off, most, ok ? "" : "   FAILED");
}

int added = 0;
void add(Replay<Wheel>& replay, int count) {  // the next `count` ids
    std::vector<Sample<Wheel>> samples;
    for (int i = 0; i < count; i++) samples.push_back(Wheel::sample(added++, 0));
    replay.add(samples.data(), count);
}
std::vector<Sample<Wheel>> draw(Replay<Wheel>& replay, Random& random, int count) {
    static auto* out = device<Sample<Wheel>>(CAPACITY);
    CHECK_CUDA(cudaMemset(out, 0xff, count * sizeof(*out)));  // so that nothing is left unwritten
    replay.draw(random, count, out);
    return to_host(out, count);
}
bool same(const std::vector<Sample<Wheel>>& a, const std::vector<Sample<Wheel>>& b) {
    bool same = a.size() == b.size();
    for (size_t i = 0; same && i < a.size(); i++)
        same = a[i].input.id == b[i].input.id && a[i].input.turned == b[i].input.turned;
    return same;
}

// a draw of everything held: exactly the newest ids, each turned correctly
void check_all(const char* what, Replay<Wheel>& replay, Random& random, int size) {
    int wrong = abs(replay.size() - size);
    std::set<int> ids;
    for (const Sample<Wheel>& s : draw(replay, random, replay.size())) {
        const Sample<Wheel> want = Wheel::sample(s.input.id, s.input.turned);
        ids.insert(s.input.id);
        wrong += s.input.id < added - size || s.input.id >= added || s.input.turned < 0 || s.input.turned >= 5;
        wrong += memcmp(s.policy, want.policy, sizeof s.policy) || memcmp(s.legal, want.legal, sizeof s.legal) ||
                 s.result != want.result || s.search_value != want.search_value || memcmp(s.labels, want.labels, sizeof s.labels);
    }
    report(what, wrong + abs(int(ids.size()) - size), 0);
}

// how unevenly things fell among equally likely cases: about 0, give or take 1, and less for the
// positions, which a batch never repeats
double uneven(const std::vector<int>& counts) {
    double total = 0, chi = 0;
    for (int c : counts) total += c;
    const double each = total / counts.size(), freedom = counts.size() - 1;
    for (int c : counts) chi += (c - each) * (c - each) / each;
    return (chi - freedom) / sqrt(2 * freedom);
}

#ifdef __CUDACC__
__global__ void k_wait(int64_t ticks) {
    for (const int64_t from = clock64(); clock64() - from < ticks;) {}
}
#endif
}  // namespace

int main() {
    Random random{1};
    Replay<Wheel> replay(CAPACITY);
    add(replay, 5);
    check_all("5 positions: wrong", replay, random, 5);
    add(replay, 595);
    check_all("600 positions: wrong", replay, random, 600);
    add(replay, 900);
    check_all("the newest 1000 of 1500: wrong", replay, random, CAPACITY);
    add(replay, 2300);
    check_all("the newest 1000, from more than fit at once: wrong", replay, random, CAPACITY);
    add(replay, 123);

    {  // which positions and symmetries come up, and at which place of the batch
        constexpr int DRAWS = 300;
        std::vector<int> ids(CAPACITY), turns(5), first(20), pairs(100), both(50);
        int twice = 0;
        for (int d = 0; d < DRAWS; d++) {
            const auto samples = draw(replay, random, COUNT);
            std::vector<char> seen(CAPACITY);
            for (const auto& s : samples) {
                const int id = s.input.id - (added - CAPACITY);
                twice += seen[id]++;
                ids[id]++, turns[s.input.turned]++, both[id / 100 * 5 + s.input.turned]++;
            }
            auto tenth = [&](int i) { return (samples[i].input.id - (added - CAPACITY)) / 100; };
            first[(samples[0].input.id - (added - CAPACITY)) / 50]++;
            for (int i = 0; i < COUNT; i += 2) pairs[tenth(i) * 10 + tenth(i + 1)]++;
        }
        report("positions twice in a batch", twice, 0);
        report("positions, uneven by", uneven(ids), 5);
        report("symmetries, uneven by", uneven(turns), 5);
        report("symmetries of a tenth of the positions, uneven by", uneven(both), 5);
        report("the first of a batch, uneven by", uneven(first), 5);
        report("neighbours in a batch, uneven by", uneven(pairs), 5);
    }
    {  // the draw depends on `random` alone
        Random a{7}, b{7}, c{8};
        const auto one = draw(replay, a, COUNT);
        report("the same numbers draw another batch", !same(one, draw(replay, b, COUNT)), 0);
        report("the next numbers draw the same batch", same(one, draw(replay, a, COUNT)), 0);
        report("other numbers draw the same batch", same(one, draw(replay, c, COUNT)), 0);
    }
    {  // saved and loaded
        const std::string path = std::filesystem::temp_directory_path() / ("replay_test." + std::to_string(getpid()));
        StateFile file(path, true);
        replay.keep(file);
        file.place();
        auto loaded = [&](int capacity) {
            StateFile file(path, false);
            auto* r = new Replay<Wheel>(capacity);
            r->keep(file);
            return r;
        };
        Replay<Wheel>&again = *loaded(CAPACITY), &smaller = *loaded(400), &larger = *loaded(5000);
        std::filesystem::remove(path);
        Random a{7}, b{7};
        report("a loaded buffer draws another batch", !same(draw(replay, a, COUNT), draw(again, b, COUNT)), 0);
        check_all("loaded into a smaller one: wrong", smaller, random, 400);
        check_all("loaded into a larger one: wrong", larger, random, CAPACITY);
        const int before = added;
        add(replay, 50), added = before, add(again, 50);
        report("and another after more positions", !same(draw(replay, a, COUNT), draw(again, b, COUNT)), 0);
    }
    {  // trimming keeps the newest rows, and hyperbolic buffer_window() matches B*N/(H+N)
        Replay<Wheel> trimmed(CAPACITY);
        const int base = added;
        add(trimmed, 800);
        trimmed.trim(350);
        check_all("trimmed to 350 of 800: wrong", trimmed, random, 350);
        trimmed.trim(900);  // no-op when limit > held
        check_all("trim above held is a no-op: wrong", trimmed, random, 350);
        add(trimmed, 500);  // wraps across capacity after trim
        trimmed.trim(600);
        check_all("trimmed to 600 after wrap: wrong", trimmed, random, 600);
        int w_bad = 0;
        w_bad += buffer_window(10'000'000, 0, 500'000) != 10'000'000;
        w_bad += buffer_window(10'000'000, 10'000'000, 0) != 0;
        w_bad += std::abs(buffer_window(10'000'000, 10'000'000, 10'000'000) - 5'000'000) > 1;
        w_bad += std::abs(buffer_window(10'000'000, 10'000'000, int64_t(800) * 65536) - 8'398'000) > 1'000;
        w_bad += std::abs(buffer_window(10'000'000, 10'000'000, int64_t(1500) * 65536) - 9'076'000) > 1'000;
        report("buffer_window() hyperbolic scaling wrong", w_bad, 0);
        (void)base;
    }
#ifdef __CUDACC__
    {  // a draw returns while the GPU is busy
        static auto* out = device<Sample<Wheel>>(COUNT);
        const double from = seconds_now();
        LAUNCH(1, 1, k_wait, 50'000'000);
        replay.draw(random, COUNT, out);
        const double returned = seconds_now() - from;
        CHECK_CUDA(cudaDeviceSynchronize());
        report("a draw's return, of the time the GPU was busy", returned / (seconds_now() - from), 0.2);
    }
#endif
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}

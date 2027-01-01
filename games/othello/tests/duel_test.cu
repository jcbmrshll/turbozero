// precision: cpu
// The duel of two networks: its openings, its pairs of games against games played one by one, how it counts them, and
// with a network small enough for the CPU the whole program.
#include <unistd.h>

#include <map>

#include "../duel.cuh"

using namespace othello::duel;
using State = Othello::State;
using Input = Othello::Input;

int failed = 0;
void check(const char* what, bool ok) {
    failed += !ok;
    printf("%-88s %s\n", what, ok ? "ok" : "FAILED");
}
bool near(double a, double b, double by = 1e-9) { return std::fabs(a - b) < by; }
std::string refusal(const auto& act) {
    try {
        return act(), "";
    } catch (const std::exception& e) {
        return e.what();
    }
}
const std::string FOLDER = std::filesystem::temp_directory_path() / ("duel_test." + std::to_string(getpid()));

std::vector<Pair> pairs_of(std::initializer_list<std::pair<int, Pair>> some) {
    std::vector<Pair> all;
    for (const auto& [count, pair] : some) all.insert(all.end(), count, pair);
    return all;
}

void test_counts() {
    // each opening wins for the side that began: 200 games, and not the least doubt
    Summary s = summarize(pairs_of({{50, {GGS, {8, -8}}}, {50, {GGS, {-2, 2}}}}));
    check("pairs of 1 : 1 are 0 Elo, give or take 0", s.games == 200 && s.wins == 100 && s.losses == 100 && s.score.mean == 0.5 && s.elo.mean == 0 &&
                                                         s.elo.low == 0 && s.elo.high == 0 && s.margin.mean == 0 && s.margin.half() == 0);
    // by hand: a mean of 0.6, a variance of (20 * 0.4^2 + 80 * 0.1^2) / 99, and 1.96 of the square root of a 100th of it
    s = summarize(pairs_of({{20, {GGS, {4, 6}}}, {80, {GGS, {10, -10}}}}));
    check("60% of the points, as 20 pairs of 2 : 0 in 100", s.wins == 120 && s.losses == 80 && near(s.score.mean, 0.6) && near(s.score.half(), 0.03939675842017752));
    check("its Elo, and the ends of the interval", near(s.elo.mean, 70.43650362227247, 1e-8) && near(s.elo.low, 42.3195023990614, 1e-8) &&
                                                      near(s.elo.high, 99.49632150392279, 1e-8));
    check("its discs", near(s.margin.mean, 1) && near(s.margin.half(), 1.959963984540054 * std::sqrt((20 * 16 + 80) / 99.0 / 100)));
    const Summary wide = summarize(pairs_of({{60, {GGS, {4, 6}}}, {40, {GGS, {-4, -6}}}}));
    check("the same 60% is far less sure if pairs go 2 : 0 or 0 : 2", near(wide.score.mean, 0.6) && near(wide.score.half(), 1.959963984540054 * std::sqrt(0.24 / 99)));
    s = summarize(pairs_of({{1, {GGS, {-2, -2}}}, {2, {GGS, {0, -2}}}, {3, {GGS, {0, 0}}}, {4, {GGS, {2, 0}}}, {5, {GGS, {2, 2}}}}));
    check("draws", s.wins == 14 && s.draws == 12 && s.losses == 4 && near(s.score.mean, 20.0 / 30) &&
                       std::equal(s.by_points, s.by_points + 5, std::vector{1, 2, 3, 4, 5}.begin()));
    s = summarize(pairs_of({{9, {GGS, {2, 2}}}}));
    check("all the points are infinite Elo", std::isinf(s.elo.mean) && s.elo.mean > 0 && summarize(pairs_of({{9, {GGS, {-2, -2}}}})).elo.mean < -1e9);
    s = summarize(pairs_of({{1, {GGS, {2, -2}}}}));
    check("one pair has no interval", s.elo.mean == 0 && std::isnan(s.elo.low) && std::isnan(s.elo.high) && std::isnan(s.score.low));
    s = summarize(pairs_of({{1, {GGS, {2, 2}}}, {1, {GGS, {-2, -2}}}}));
    check("an interval past all the points ends in infinite Elo", s.elo.low == -INFINITY && s.elo.high == INFINITY);
}

bool same(const std::vector<Opening>& a, const std::vector<Opening>& b) {
    return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Opening& x, const Opening& y) {
        return x.at.me == y.at.me && x.at.opp == y.at.opp && x.kind == y.kind;
    });
}

void test_openings() {
    OpeningSettings settings{.pairs = 1000};
    const std::vector<Opening> all = openings(settings);
    std::set<std::pair<uint64_t, uint64_t>> different;
    bool right = true, ood = true;
    int flipsight = 0, reachable = 0;
    for (const Opening& o : all) {
        const Input x = othello::canonical_board(o.at.me, o.at.opp);
        different.insert({x.me, x.opp});
        right &= std::popcount(o.at.me | o.at.opp) == 12 && Othello::position(o.at.me, o.at.opp, 0).moves;
        flipsight += o.kind == FLIPSIGHT;
        const bool ggs = othello::is_ggs_reachable(o.at.me, o.at.opp);
        reachable += o.kind == FLIPSIGHT && ggs, right &= o.kind == FLIPSIGHT || ggs;
    }
    check("1000 openings of 12 discs, all different, half of them FlipSight's", right && different.size() == 1000 && flipsight == 500);
    check("of which GGS can give about half", reachable > 180 && reachable < 320);
    check("the same seed gives the same", same(all, openings(settings)));
    settings.pairs = 300;
    check("and fewer pairs the first of them", same({all.begin(), all.begin() + 300}, openings(settings)));
    settings.seed = 2;
    check("another seed gives others", !same({all.begin(), all.begin() + 300}, openings(settings)));
    settings.ood_only = true, settings.share = 0.25f, flipsight = 0;
    for (const Opening& o : openings(settings)) flipsight += o.kind == FLIPSIGHT, ood &= (o.kind == GGS) == othello::is_ggs_reachable(o.at.me, o.at.opp);
    check("with --opening-ood-only FlipSight's are none that GGS can give", ood && flipsight == 75);

    std::string plain, scored;
    for (const Opening& o : all) {
        plain.append(reinterpret_cast<const char*>(&o.at), 16), scored.append(reinterpret_cast<const char*>(&o.at), 16);
        for (int a = 0; a < 64; a++) scored += char(Othello::position(o.at.me, o.at.opp, 0).moves >> a & 1 ? a - 30 : -128);
    }
    replace_file(FOLDER + "/plain", plain), replace_file(FOLDER + "/scored", scored), replace_file(FOLDER + "/short", plain.substr(0, 24));
    replace_file(FOLDER + "/wrong", plain.substr(0, 32) + std::string(16, '\0'));
    settings = {.pairs = 1000, .file = FOLDER + "/plain"};
    const std::vector<Opening> from = openings(settings);
    std::multiset<uint64_t> had, got;
    for (int i = 0; i < 1000; i++) had.insert(all[i].at.me), got.insert(from[i].at.me), right &= from[i].kind == FROM_FILE;
    check("a file's, each once, in another order", right && had == got && !same(all, from));
    settings.file = FOLDER + "/scored";
    check("the same from a file with scores", same(from, openings(settings)));
    settings.pairs = 1001;
    check("not more than it has", refusal([&] { openings(settings); }).find("fewer than the pairs") != std::string::npos);
    for (const char* name : {"/short", "/wrong", "/none"}) right &= !refusal([&] { read_openings(FOLDER + name); }).empty();
    check("nor from a file of something else, or none", right);
}

// Plays by the board alone, and checks what it is told
struct Scripted : Player {
    explicit Scripted(int taste) : taste(taste) {}
    int taste, wrong = 0;
    std::map<int, State> boards;
    std::map<int, uint64_t> seeds;

    static int choice(const State& s, int taste) {  // some move that depends on all of the board
        uint64_t moves = s.moves;
        for (uint64_t n = Random{s.me * 31 ^ s.opp ^ uint64_t(taste)}.next() % std::popcount(moves); n--;) moves &= moves - 1;
        return std::countr_zero(moves);
    }
    void start(int place, const State& at, uint64_t seed) override { boards[place] = at, seeds[place] = seed; }
    void advance(int place, int action) override { wrong += !Othello::legal(boards[place], action), Othello::play(boards[place], action); }
    void search(const std::function<bool(int)>& turn, const std::function<bool(int, int)>& moved) override {
        for (auto& [place, board] : boards)
            for (bool mine = turn(place); mine;) {
                wrong += std::popcount(board.moves) < 2 || Othello::over(board), spent.moves++;
                mine = moved(place, choice(board, taste));
            }
    }
};

int play_alone(const Input& from, const int (&tastes)[2], int solve) {  // the first player's margin
    State s = Othello::position(from.me, from.opp, 0);
    while (!Othello::over(s) && OthelloEndgame::empties(s) > solve)
        Othello::play(s, s.moves ? Scripted::choice(s, tastes[Othello::player(s)]) : Othello::PASS);
    return Othello::margin(Othello::over(s) ? s : OthelloEndgame::Solver().end(s), 0);
}

void test_games() {
    const std::vector<Opening> from = openings({.pairs = 40});
    for (const int solve : {0, 9}) {
        bool right = true, whole = true;
        int wrong = 0;
        for (const int together : {1, 7, 1000}) {
            Scripted a(1), b(2);
            int64_t last = -1, all = 0;
            const std::vector<Pair> pairs = Duel(a, b, from, together, solve, 5).play([&](int64_t done, int64_t of) {
                whole &= done >= last && done <= of, last = done, all = of;
            }, 2);
            whole &= last == all && all == 2 * 40 * (52 - solve);
            right &= pairs.size() == from.size();
            for (size_t i = 0; i < pairs.size(); i++) {
                right &= pairs[i].kind == from[i].kind && pairs[i].margins[0] == play_alone(from[i].at, {1, 2}, solve) &&
                         pairs[i].margins[1] == -play_alone(from[i].at, {2, 1}, solve);
            }
            wrong += a.wrong + b.wrong;
        }
        check(solve ? "the same, with the last 9 squares solved" : "each pair has the margins of its games played alone, however many at once", right);
        check("  players are told every move, and only asked where they have a choice", !wrong);
        check("  the progress gets to the end", whole);
    }
    Scripted a(3), b(3);
    const Summary s = summarize(Duel(a, b, from, 1000, 0, 5).play([](int64_t, int64_t) {}, 2));
    bool right = true;
    for (int i = 0; i < 40; i++) right &= a.seeds[2 * i] == b.seeds[2 * i + 1] && b.seeds[2 * i] == a.seeds[2 * i + 1] && a.seeds[2 * i] != b.seeds[2 * i];
    check("a player against itself is 0 Elo for sure, as both of its games have the same seeds", right && s.elo.mean == 0 && s.elo.half() == 0);
}

// A network of three numbers: what it expects is its first times how many more moves it has, and its policy is flat but
// for the corners
struct Mobility {
    static constexpr int STATISTICS = 1;
    static std::vector<Param> params() {
        return {{"moves", 0, {1}}, {"norm.a", 1, {1}, 0, 1, Decay::NONE, false, 0}, {"corners", 2, {1}}};
    }
    Mobility(int, Mode) {}
    void forward(Mode, const real_t* w, Statistics, const Input* x, int count, real_t* const* outputs) {
        LAUNCH(count, 1, answer, w, x, outputs[0], outputs[1]);
    }
    void backward(const real_t*, const Input*, int, const real_t* const*, real_t*) {}
    static void answer(const real_t* w, const Input* inputs, real_t* policy, real_t* value) {
        const Input& x = inputs[blockIdx.x];
        auto moves = [](uint64_t me, uint64_t opp) { return std::popcount(Othello::position(me, opp, 0).moves); };
        value[blockIdx.x] = w[0] * (moves(x.me, x.opp) - moves(x.opp, x.me));
        for (int a = 0; a < Othello::ACTIONS; a++) policy[blockIdx.x * Othello::ACTIONS + a] = a == 0 || a == 7 || a == 56 || a == 63 ? w[2] : 0;
    }
};
struct Another : Mobility {  // the same with one more tensor
    using Mobility::Mobility;
    static std::vector<Param> params() {
        auto all = Mobility::params();
        return all.push_back({"more", 3, {2, 2}}), all;
    }
};
struct Discs {
    static constexpr const char* NAME = "discs";
    static constexpr int OUTPUTS = 1;
    static constexpr float MOST = 64;
    static real_t value(const real_t* out) { return *out; }
    static real_t loss(const real_t*, const Sample<Othello>&, real_t*) { return 0; }
    static float outcome(const State& end, int player) { return Othello::margin(end, player); }
    static float as_result(float margin) { return margin / 64; }
};
using Small = Heads<Policy<Othello>, Discs>;

int program(std::vector<std::string> words, const std::string& out) {
    words.insert(words.end(), {"--json", FOLDER + out, "--threads", "4"});
    return run(words, {arch<Mobility, Small>("mobility"), arch<Another, Small>("another")});
}
double number(const std::string& json, const std::string& part, const std::string& name) {  // the first of that name from `part` on
    const std::string key = "\"" + name + "\": ";
    const size_t at = json.find(key, json.find("\"" + part + "\": "));
    return at == std::string::npos ? NAN : atof(json.c_str() + at + key.size());
}

void test_program() {
    const std::string good = FOLDER + "/good.weights", bad = FOLDER + "/bad.weights", other = FOLDER + "/other.weights";
    auto write = [](const std::string& path, float moves, bool more) {
        std::vector<Tensor> all{{"moves", {1}, {moves}}, {"norm.a", {1}, {1}}, {"corners", {1}, {1.5f}}};
        if (more) all.push_back({"more", {2, 2}, {0, 0, 0, 0}});
        all.push_back({"norm.mean", {1}, {0}}), all.push_back({"norm.var", {1}, {1}});
        write_weights(path, all);
    };
    write(good, 1, false), write(bad, -1, false), write(other, 1, true);

    const std::vector<std::string> short_one{"--pairs", "16", "--visits", "40", "--endgame-depth", "8"};
    auto against = [&](const std::string& a, const std::string& b, std::vector<std::string> more = {}) {
        std::vector<std::string> words{"--weights-a", a, "--weights-b", b};
        words.insert(words.end(), short_one.begin(), short_one.end()), words.insert(words.end(), more.begin(), more.end());
        return program(words, "/out") ? std::string() : read_file(FOLDER + "/out");
    };
    std::string json = against(good, good);
    check("a network against itself: every pair is 1 : 1", number(json, "all", "games") == 32 && number(json, "elo", "mean") == 0 && number(json, "elo", "high") == 0);
    // Solving evens the two out: both play the end perfectly.
    const std::vector<std::string> unsolved{"--visits", "60", "--pairs", "8", "--endgame-depth", "0"};
    json = against(good, bad, unsolved);
    const double score = number(json, "score", "mean");
    check("one that likes to have moves beats one that doesn't", score > 0.8 && number(json, "all", "wins") > 12);
    check("half of the openings are of each kind", number(json, "flipsight", "games") == 8 && number(json, "ggs", "games") == 8);
    check("the other way around it is the same with the signs changed", near(number(against(bad, good, unsolved), "score", "mean"), 1 - score));
    json = against(good, good, {"--visits-b", "4"});
    check("it beats itself with a tenth of the visits", number(json, "score", "low") > 0.5 && number(json, "a", "visits") == 40 && number(json, "b", "visits") == 4);
    check("which the network's work shows", number(json, "a", "evaluated") > 4 * number(json, "b", "evaluated") && number(json, "b", "moves") > 16 * 30);
    json = against(good, other, {"--batch", "7", "--pairs", "8"});
    check("networks of two kinds, each told by its file", json.find("\"arch\": \"mobility\"") < json.find("\"arch\": \"another\"") &&
                                                             json.find("\"arch\": \"another\"") != std::string::npos);
    check("and the same strength is 1 : 1 here too, a few games at once", number(json, "elo", "mean") == 0 && number(json, "elo", "high") == 0);

    write_weights(bad, {{"something", {1}, {1}}});
    check("a file of no network it knows is refused", against(good, bad).empty());
    check("so is the name of another than the file's", against(good, good, {"--arch-a", "another"}).empty() && against(good, good, {"--arch-a", "?"}).empty());
    check("and options that aren't there, or lack a value", against(good, good, {"--visit", "3"}).empty() && against(good, good, {"--visits"}).empty());
}

void test_options() {
    const std::vector<std::string> files{"--weights-a", "a", "--weights-b", "b"};
    auto with = [&](std::vector<std::string> more) { return more.insert(more.end(), files.begin(), files.end()), parse(more); };
    Settings s = with({});
    check("the defaults", s.sides[0].visits == 1024 && s.sides[1].visits == 1024 && s.openings.pairs == 1000 && s.openings.share == 0.5f &&
                              !s.openings.ood_only && s.prior_temperature == 1.5f && s.endgame_depth == 12 && s.together() == 2000);
    s = with({"--visits-b", "300", "--visits", "200", "--opening-ood-only", "1", "--pairs", "5"});
    check("visits for both, and for one", s.sides[0].visits == 200 && s.sides[1].visits == 300 && s.openings.ood_only && s.together() == 10);
    check("fewer games at once where they take more memory", with({"--visits", "65536"}).together() < 200);
    check("one network isn't enough", !refusal([] { parse({"--weights-a", "a"}); }).empty());
}

int main() {
    std::filesystem::create_directories(FOLDER);
    test_counts();
    test_openings();
    test_games();
    test_options();
    test_program();
    std::filesystem::remove_all(FOLDER);
    printf(failed ? "%d checks FAILED\n" : "all checks passed\n", failed);
    return failed != 0;
}

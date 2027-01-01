// Two players against each other from many openings, each played twice with the colours swapped, and how much
// stronger that says one is. Nothing here knows a network: duel.cuh has the players that do.
//
// What is independent of the rest is an opening, not a game: two games from one that favours a side are likely to
// share its winner. So a pair of games counts as one number, the share of its two points that A got, and the
// intervals are those of the mean of these.
#pragma once
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <set>
#include <string>
#include <vector>

#include "endgame.h"
#include "game.h"

namespace othello::duel {

// Openings

enum Kind : uint8_t { FLIPSIGHT, GGS, FROM_FILE, KINDS };
constexpr const char* KIND_NAMES[] = {"flipsight", "ggs", "file"};
struct Opening {
    Othello::Input at;  // `me` is to move
    Kind kind;
};

struct OpeningSettings {
    int pairs = 1000;
    float share = 0.5f;     // FlipSight's, Othello::opening(); the others are GGS's, Othello::start()
    bool ood_only = false;  // FlipSight's are only those that GGS can't give (opening_filter.h)
    std::string file;       // in place of both: positions as start_file.py or engine_set.py writes them
    uint64_t seed = 1;
};

// The positions of a file: an array of Othello::Input, or of those with 64 scores behind each, as
// ScoredPosition in engine_score.cuh is. One that could be either is taken for the second
inline std::vector<Othello::Input> read_openings(const std::string& path) {
    constexpr size_t PLAIN = sizeof(Othello::Input), SCORED = PLAIN + 64;
    constexpr int8_t ILLEGAL = -128;
    const std::string bytes = read_file(path);
    if (bytes.empty()) throw std::runtime_error("there are no positions in " + path + ", if it is there at all");
    auto read = [&](size_t each) {
        std::vector<Othello::Input> all(bytes.size() / each);
        for (size_t i = 0; i < all.size(); i++) memcpy(&all[i], &bytes[i * each], PLAIN);
        return all;
    };
    bool scored = bytes.size() % SCORED == 0;
    for (size_t at = 0; scored && at < bytes.size(); at += SCORED) {
        Othello::Input x;
        memcpy(&x, &bytes[at], PLAIN);
        uint64_t moves = 0;
        for (int a = 0; a < 64; a++) moves |= uint64_t(int8_t(bytes[at + PLAIN + a]) != ILLEGAL) << a;
        scored = moves && !(x.me & x.opp) && moves == Othello::position(x.me, x.opp, 0).moves;
    }
    if (!scored && bytes.size() % PLAIN) throw std::runtime_error(path + " isn't what start_file.py or engine_set.py writes, by its size");
    const std::vector<Othello::Input> all = read(scored ? SCORED : PLAIN);
    for (size_t row = 0; row < all.size(); row++)
        if ((all[row].me & all[row].opp) || !Othello::position(all[row].me, all[row].opp, 0).moves)
            throw std::runtime_error("position " + std::to_string(row) + " of " + path + " isn't one with a move to make");
    return all;
}

// No two are alike, not even turned. The first are the same whatever the number of pairs, so a longer duel has those
// of a shorter one. The numbers they are drawn by aren't those of any training run, but training can have met the same
// positions: FlipSight has only 67,245
inline std::vector<Opening> openings(const OpeningSettings& settings) {
    Random random{Random{0x6475656cull << 32 ^ settings.seed}.next()};
    std::vector<Opening> all;
    if (!settings.file.empty()) {
        std::vector<Othello::Input> from = read_openings(settings.file);
        if (from.size() < size_t(settings.pairs))
            throw std::runtime_error(settings.file + " has " + std::to_string(from.size()) + " positions, fewer than the pairs");
        for (int i = 0; i < settings.pairs; i++) {
            std::swap(from[i], from[i + random.below(from.size() - i)]);
            all.push_back({from[i], FROM_FILE});
        }
        return all;
    }
    std::set<std::pair<uint64_t, uint64_t>> seen;
    for (int i = 0; i < settings.pairs; i++) {
        // spread evenly, so that any first part of them has the share too
        const bool flipsight = std::floor((i + 1) * double(settings.share)) > std::floor(i * double(settings.share));
        for (int tries = 0;; tries++) {
            if (tries == 10000) throw std::runtime_error("there aren't so many openings of a kind");
            const Othello::State s = !flipsight ? Othello::start(random) : settings.ood_only ? sample_ood_opening(random) : Othello::opening(random);
            const Othello::Input same = canonical_board(s.me, s.opp);
            if (!seen.insert({same.me, same.opp}).second) continue;
            all.push_back({Othello::input(s), flipsight ? FLIPSIGHT : GGS});
            break;
        }
    }
    return all;
}

// Results

struct Pair {
    Kind kind;
    int margins[2];  // A's final discs less B's: in the game that A began, and in the one that B did
    double score() const {  // 0 to 1
        double points = 0;
        for (int m : margins) points += m > 0 ? 1 : m == 0 ? 0.5 : 0;
        return points / 2;
    }
};

struct Estimate {  // of a mean, and the 95% interval around it. NaN where the numbers are too few to say
    double mean = NAN, low = NAN, high = NAN;
    double half() const { return (high - low) / 2; }
};
inline Estimate estimate(const std::vector<double>& numbers) {
    const double n = double(numbers.size());
    double sum = 0, squares = 0;
    for (double x : numbers) sum += x;
    const double mean = sum / n;
    for (double x : numbers) squares += (x - mean) * (x - mean);
    const double half = 1.959963984540054 * std::sqrt(squares / (n - 1) / n);
    return {mean, mean - half, mean + half};
}
// The difference in Elo that a share of the points stands for; infinite for none and for all of them
inline double elo(double score) { return 400 * std::log10(score / (1 - score)); }

struct Summary {
    int games = 0, wins = 0, draws = 0, losses = 0;  // A's
    int pairs = 0, by_points[5]{};                   // pairs in which A got 0, a half, 1, 1.5 and 2 points
    Estimate score, margin, elo;                     // Elo's interval is that of the score, its two ends turned into Elo
};
inline Summary summarize(const std::vector<Pair>& pairs) {
    Summary s;
    std::vector<double> scores, margins;
    for (const Pair& p : pairs) {
        for (int m : p.margins) s.wins += m > 0, s.draws += m == 0, s.losses += m < 0;
        s.by_points[int(p.score() * 4)]++;
        scores.push_back(p.score()), margins.push_back((p.margins[0] + p.margins[1]) / 2.0);
    }
    s.pairs = int(pairs.size()), s.games = 2 * s.pairs;
    s.score = estimate(scores), s.margin = estimate(margins);
    s.elo = {elo(s.score.mean), elo(std::max(s.score.low, 0.0)), elo(std::min(s.score.high, 1.0))};
    if (std::isnan(s.score.low)) s.elo.low = s.elo.high = NAN;  // which max and min can lose
    return s;
}
inline std::vector<Pair> of_kind(const std::vector<Pair>& pairs, Kind kind) {
    std::vector<Pair> some;
    for (const Pair& p : pairs)
        if (p.kind == kind) some.push_back(p);
    return some;
}

// The games

// Plays many games at once, each in a place of its own. It sees all moves of a game, the other player's too
class Player {
  public:
    virtual ~Player() = default;
    // A new game in a place. All that is random in it comes from `seed`
    virtual void start(int place, const Othello::State& at, uint64_t seed) = 0;
    virtual void advance(int place, int action) = 0;
    // Finds a move for each place where turn(place), and gives it to moved(place, action). That makes the move, by
    // advance() too, and says whether the player is to find another one there
    virtual void search(const std::function<bool(int)>& turn, const std::function<bool(int, int)>& moved) = 0;

    struct Spent {
        int64_t moves = 0, evaluated = 0;  // those searched, and the positions the network saw for them
        double seconds = 0;
    } spent;
};

// The players take turns: A makes its move in every game where it is to move, then B, and so on. After one turn of each
// every game waits for the same player, so its batches are full, though half the games began with the other one. A game
// that ends makes way for the next in its place.
//
// Moves without a choice are made without a search. A game with `solve` or fewer empty squares ends there, by
// its exact outcome: a search solves all positions after that, so both would play on perfectly.
//
// Both games of a pair, and both players in them, get seeds by who began. So two players that are the same play the
// same game twice, and every pair is 1 : 1, but for what rounding does in batches of another size
class Duel {
  public:
    Duel(Player& a, Player& b, const std::vector<Opening>& openings, int together, int solve, uint64_t seed)
        : players{&a, &b}, openings(openings), solve(solve), seed(seed), places(std::min(size_t(together), 2 * openings.size())),
          ends(2 * openings.size()) {}

    // progress(done, all), in squares to fill, after each player's turn
    std::vector<Pair> play(const std::function<void(int64_t, int64_t)>& progress, int threads = cpus()) {
        int64_t all = 0;
        for (const Opening& o : openings) all += 2 * to_fill(Othello::position(o.at.me, o.at.opp, 0));
        filled = begun = 0;
        progress(0, all);
        for (int p = 0; p < int(places.size()); p++) begin(p), places[p].turn = settle(p);
        for (int side = 0; std::any_of(places.begin(), places.end(), [](const Place& p) { return p.turn >= 0; }); side ^= 1) {
            players[side]->search([&](int p) { return places[p].turn == side; }, [&](int p, int action) {
                move(p, action);
                return (places[p].turn = settle(p)) == side;
            });
            progress(filled, all);
        }
        Threads(threads).each(int(ends.size()), [&](int game) {
            static thread_local OthelloEndgame::Solver solver;
            if (!Othello::over(ends[game])) ends[game] = solver.end(ends[game]);
        }, 1);
        std::vector<Pair> pairs;
        for (size_t i = 0; i < openings.size(); i++)
            pairs.push_back({openings[i].kind, {Othello::margin(ends[2 * i], 0), Othello::margin(ends[2 * i + 1], 1)}});
        return pairs;
    }

  private:
    struct Place {
        int game = -1;  // number 2i is the one of opening i that A begins, 2i + 1 the one that B does
        Othello::State at{};
        int turn = -1;  // 0 if A is to move, 1 if B is, or -1: it has no game
    };
    bool ended(const Othello::State& s) const { return Othello::over(s) || OthelloEndgame::empties(s) <= solve; }
    int to_fill(const Othello::State& s) const { return std::max(0, OthelloEndgame::empties(s) - solve); }

    void begin(int p) {  // the next game, if there is one
        Place& place = places[p];
        place.game = begun < int64_t(ends.size()) ? int(begun++) : -1;
        if (place.game < 0) return;
        const Othello::Input& x = openings[place.game / 2].at;
        place.at = Othello::position(x.me, x.opp, 0);
        for (int seat = 0; seat < 2; seat++)
            players[seat ^ (place.game & 1)]->start(p, place.at, Random{Random{seed}.next() ^ (uint64_t(place.game / 2) << 1 | seat)}.next());
    }
    void move(int p, int action) {
        Place& place = places[p];
        filled += to_fill(place.at);
        Othello::play(place.at, action);
        filled -= to_fill(place.at);
        if (Othello::over(place.at)) return;
        for (Player* player : players) player->advance(p, action);
    }
    // Goes on to where a player has a choice, maybe in the next game: who it is, or -1
    int settle(int p) {
        Place& place = places[p];
        while (place.game >= 0) {
            const uint64_t moves = place.at.moves;
            if (ended(place.at)) filled += to_fill(place.at), ends[place.game] = place.at, begin(p);
            else if (!moves) move(p, Othello::PASS);
            else if (std::has_single_bit(moves)) move(p, std::countr_zero(moves));
            else return Othello::player(place.at) ^ (place.game & 1);
        }
        return -1;
    }

    Player* const players[2];
    const std::vector<Opening> openings;
    const int solve;
    const uint64_t seed;
    std::vector<Place> places;
    std::vector<Othello::State> ends;  // by game: where it was over, or is to be solved
    int64_t begun = 0, filled = 0;
};

// The program's options, and what it says at the end

struct Side {
    std::string weights, arch;  // a file, and a name or nothing: then the file's tensors say which it is
    int visits = 0;
};
struct Settings {
    Side sides[2];
    OpeningSettings openings;
    float prior_temperature = 1.5f, value_scale = 6;  // visits_curve.cuh's, and those of the runs
    int batch = 0;  // games at once; 0: all, but no more than memory allows
    int endgame_depth = 12;
    int threads = cpus();
    std::string json;

    int together() const {
        // A tree keeps what it found in the moves before: about 3 searches, of 400 bytes a visit. 16 GB for both players'
        const int64_t fit = (int64_t(16) << 30) / (int64_t(3 * 400) * (sides[0].visits + sides[1].visits));
        return int(std::min(int64_t(2) * openings.pairs, batch ? int64_t(batch) : std::clamp(fit, int64_t(16), int64_t(2048))));
    }
};
constexpr const char* USAGE =
    "  --weights-a PATH, --weights-b PATH   the two networks\n"
    "  --arch-a NAME, --arch-b NAME         which they are, if the files' tensors shouldn't say it\n"
    "  --visits N, --visits-a N, --visits-b N   a move's, on top of those kept from the moves before (1024)\n"
    "  --pairs N                openings, each played twice (1000)\n"
    "  --opening-share F        of FlipSight's openings, the others are GGS's (0.5)\n"
    "  --opening-ood-only 0|1   of FlipSight's only those that GGS can't give (0)\n"
    "  --start-file PATH        openings from a file of start_file.py or engine_set.py\n"
    "  --seed N                 of the openings, and of ties in the search (1)\n"
    "  --prior-temp F           what both divide their policy's logits by (1.5)\n"
    "  --batch N                games at once (all, up to 2048)\n"
    "  --endgame-depth N        empty squares from which on positions are solved, or 0 (12)\n"
    "  --threads N              (the CPUs there are)\n"
    "  --json PATH              the results, for programs\n";

inline Settings parse(const std::vector<std::string>& words) {
    Settings s;
    int visits = 1024, ood = 0, seed = 1;
    constexpr double MANY = 1e9;
    std::vector<Setting> all = {
        {"--weights-a", &s.sides[0].weights}, {"--weights-b", &s.sides[1].weights},
        {"--arch-a", &s.sides[0].arch}, {"--arch-b", &s.sides[1].arch},
        {"--visits", &visits, 1, MANY}, {"--visits-a", &s.sides[0].visits, 1, MANY}, {"--visits-b", &s.sides[1].visits, 1, MANY},
        {"--pairs", &s.openings.pairs, 1, MANY / 2}, {"--opening-share", &s.openings.share, 0, 1},
        {"--opening-ood-only", &ood, 0, 1}, {"--start-file", &s.openings.file}, {"--seed", &seed, 0, MANY},
        {"--prior-temp", &s.prior_temperature, 0.001, 1000}, {"--batch", &s.batch, 1, MANY},
        {"--endgame-depth", &s.endgame_depth, 0, 30}, {"--threads", &s.threads, 1, 4096}, {"--json", &s.json}};
    for (size_t i = 0; i < words.size(); i += 2) {
        const auto found = std::find_if(all.begin(), all.end(), [&](const Setting& x) { return x.name == words[i]; });
        if (found == all.end()) throw std::runtime_error("there is no option " + words[i]);
        if (i + 1 == words.size()) throw std::runtime_error(words[i] + " needs a value");
        found->set(words[i + 1]);
    }
    for (Side& side : s.sides) {
        if (side.weights.empty()) throw std::runtime_error("--weights-a and --weights-b are needed");
        if (!side.visits) side.visits = visits;
    }
    s.openings.ood_only = ood, s.openings.seed = uint64_t(seed);
    return s;
}

inline std::string format(const char* how, auto... values) {
    char text[512];
    snprintf(text, sizeof text, how, values...);
    return text;
}

// for people
inline std::string text(const Settings& settings, const std::vector<Pair>& pairs, const Player::Spent (&spent)[2], double seconds) {
    std::string out;
    auto add = [&](const char* name, const std::vector<Pair>& some) {
        const Summary s = summarize(some);
        if (!s.pairs) return;
        out += format("%-10s %6d games  +%d =%d -%d  score %.2f%% ± %.2f  Elo %+.1f [%+.1f, %+.1f]  discs %+.3f ± %.3f\n", name, s.games,
                      s.wins, s.draws, s.losses, 100 * s.score.mean, 100 * s.score.half(), s.elo.mean, s.elo.low, s.elo.high, s.margin.mean, s.margin.half());
    };
    out += "A against B, with 95% intervals over the pairs of games:\n";
    add("all", pairs);
    int kinds = 0;
    for (int k = 0; k < KINDS; k++) kinds += !of_kind(pairs, Kind(k)).empty();
    for (int k = 0; kinds > 1 && k < KINDS; k++) add(KIND_NAMES[k], of_kind(pairs, Kind(k)));
    const Summary s = summarize(pairs);
    out += format("pairs by A's points, 0 to 2: %d %d %d %d %d\n", s.by_points[0], s.by_points[1], s.by_points[2], s.by_points[3], s.by_points[4]);
    for (int i = 0; i < 2; i++) {
        const Player::Spent& p = spent[i];
        out += format("%c: %s, %d visits, %lld moves in %.1f s: %.3f ms a move, %.0f positions/s\n", "AB"[i], settings.sides[i].arch.c_str(),
                      settings.sides[i].visits, (long long)p.moves, p.seconds, 1000 * p.seconds / double(p.moves), double(p.evaluated) / p.seconds);
    }
    return out + format("%.1f s, %.2f games/s\n", seconds, s.games / seconds);
}

// for programs. What isn't a finite number is null
inline std::string json(const Settings& settings, const std::vector<Pair>& pairs, const Player::Spent (&spent)[2], double seconds) {
    auto number = [](double x) { return std::isfinite(x) ? shortest(x) : std::string("null"); };
    auto of = [&](const Estimate& e) { return "{\"mean\": " + number(e.mean) + ", \"low\": " + number(e.low) + ", \"high\": " + number(e.high) + "}"; };
    auto summary = [&](const std::vector<Pair>& some) {
        const Summary s = summarize(some);
        std::string points;
        for (int n : s.by_points) points += (points.empty() ? "" : ", ") + std::to_string(n);
        return format("{\"games\": %d, \"wins\": %d, \"draws\": %d, \"losses\": %d, \"pairs_by_points\": [", s.games, s.wins, s.draws, s.losses) +
               points + "], \"score\": " + of(s.score) + ", \"elo\": " + of(s.elo) + ", \"discs\": " + of(s.margin) + "}";
    };
    const OpeningSettings& o = settings.openings;
    std::string out = "{\"pairs\": " + std::to_string(o.pairs) + ", \"opening_share\": " + number(o.share) +
                      ", \"opening_ood_only\": " + std::to_string(int(o.ood_only)) + ", \"start_file\": " + in_quotes(o.file) +
                      ", \"seed\": " + std::to_string(o.seed) + ", \"prior_temperature\": " + number(settings.prior_temperature) +
                      ", \"endgame_depth\": " + std::to_string(settings.endgame_depth) + ", \"games_at_once\": " + std::to_string(settings.together()) +
                      ",\n \"seconds\": " + number(seconds) + ", \"games_per_second\": " + number(2 * double(pairs.size()) / seconds);
    for (int i = 0; i < 2; i++) {
        const Side& side = settings.sides[i];
        const Player::Spent& p = spent[i];
        out += std::string(",\n \"") + "ab"[i] + "\": {\"weights\": " + in_quotes(side.weights) + ", \"arch\": " + in_quotes(side.arch) +
               ", \"visits\": " + std::to_string(side.visits) + ", \"moves\": " + std::to_string(p.moves) + ", \"evaluated\": " +
               std::to_string(p.evaluated) + ", \"seconds\": " + number(p.seconds) + "}";
    }
    out += ",\n \"all\": " + summary(pairs);
    for (int k = 0; k < KINDS; k++)
        if (const auto some = of_kind(pairs, Kind(k)); !some.empty()) out += std::string(",\n \"") + KIND_NAMES[k] + "\": " + summary(some);
    return out + "}\n";
}
}  // namespace othello::duel

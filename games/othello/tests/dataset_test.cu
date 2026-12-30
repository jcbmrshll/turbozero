// Datasets (generate.cuh), by a small network of the 12x128's kind with random weights: a file has the same bytes whatever
// is played beside its games, and what it says of them is so.
#include <unistd.h>

#include "../../../core/trainer.cuh"
#include "../12x128/12x128.cuh"
#include "../generate.cuh"

using Small = RayNetwork<othello::Rays<1, 32, true, true>>;

int failed = 0;
void check(const char* what, bool ok) {
    failed += !ok;
    if (!ok) printf("%s: FAILED\n", what);
}

// A file's columns, by dataset.h's first lines
struct File {
    std::map<std::string, std::string> settings;
    std::map<std::string, std::pair<std::string, size_t>> columns;  // the bytes, and the rows
    explicit File(const std::string& bytes) {
        std::istringstream text(bytes);
        std::string line, name, type;
        while (std::getline(text, line) && !line.empty()) settings[line.substr(0, line.find(' '))] = line.substr(line.find(' ') + 1);
        std::vector<std::tuple<std::string, size_t, size_t>> all;
        for (size_t count, width; std::getline(text, line) && !line.empty(); all.push_back({name, count, count * width * (type[1] - '0')}))
            std::istringstream(line) >> name >> type >> count >> width;
        size_t at = othello::padded(text.tellg());
        for (const auto& [name, count, size] : all) columns[name] = {bytes.substr(at, size), count}, at += othello::padded(size);
        check("a file's size", at == bytes.size());
    }
    template <class T>
    const T* get(const std::string& name) const { return reinterpret_cast<const T*>(columns.at(name).first.data()); }
    size_t rows(const std::string& name) const { return columns.at(name).second; }
};

std::string make(const std::string& dir, othello::GenerateSettings s, int games, int threads, const char* files, int file) {
    std::filesystem::remove_all(dir + "/out");
    s.dir = dir + "/out", s.games = games, s.files = files;
    Scope scope;
    othello::Generator<Small, GameHeads> generator(s, threads);
    check("it makes all", generator.make());
    char name[32];
    snprintf(name, sizeof name, "/%06d.games", file);
    return read_file(s.dir + name);
}

// Every game replayed by the rules, and every label against the board that it ends on
void check_games(const File& f, const othello::GenerateSettings& s) {
    enum { FULL = 1, PROVEN = 4, PERFECT = 16, NEXT_PERFECT = 32 };
    const auto *me = f.get<uint64_t>("me"), *opp = f.get<uint64_t>("opp"), *legal = f.get<uint64_t>("legal");
    const auto *player = f.get<uint8_t>("player"), *flags = f.get<uint8_t>("flags"), *action = f.get<uint8_t>("action");
    const auto *next = f.get<uint8_t>("next_action"), *to = f.get<uint8_t>("moves_to_outcome"), *line = f.get<uint8_t>("solve_line");
    const auto *visits = f.get<uint16_t>("visits"), *early = f.get<uint16_t>("early_visits");
    const auto *q = f.get<__half>("q"), *prior = f.get<__half>("noisy_prior");
    const auto* margin = f.get<int8_t>("margin");
    const auto* value = f.get<float>("search_value");
    ::Solver solver;
    size_t m = 0, solve = 0;
    bool boards = true, moves = true, labels = true, counts = true, priors = true, values = true, solves = true, distances = true;
    int two = 0, stopped = 0, passes = 0, full = 0;
    for (size_t g = 0; g < f.rows("game_moves"); g++) {
        Othello::State at = Othello::position(f.get<uint64_t>("start_me")[g], f.get<uint64_t>("start_opp")[g], f.get<uint8_t>("start_player")[g]);
        const size_t first = m, end = m + f.get<uint8_t>("game_moves")[g], last_solve = solve + f.get<uint8_t>("game_solves")[g];
        std::vector<Othello::State> all, ends;  // its positions; where its solves lead, or itself
        std::vector<int> plies;                  // of those solved
        for (; m < end; m++) {
            all.push_back(at);
            boards &= at.me == me[m] && at.opp == opp[m] && at.player == player[m] && at.moves == legal[m] && !Othello::over(at);
            moves &= Othello::legal(at, action[m]) && (m + 1 == end || next[m] == action[m + 1]);
            moves &= !!(flags[m] & PERFECT) == (m + 1 == end && solve < last_solve && f.get<uint8_t>("solve_ply")[last_solve - 1] == m - first);
            passes += action[m] == Othello::PASS;
            const int choices = std::max(1, __builtin_popcountll(at.moves));
            int sum = 0, sum_early = 0;
            double expected = 0, share = 0;
            for (int i = 0; i < choices; i++) {
                sum += visits[i];
                values &= (visits[i] > 0) == !std::isnan(float(q[i])) && !(fabsf(float(q[i])) > 64);
                if (visits[i]) expected += double(visits[i]) * float(q[i]);
                if (!(flags[m] & FULL)) continue;
                counts &= early[i] <= visits[i], sum_early += early[i], share += float(prior[i]);
            }
            const bool is_full = flags[m] & FULL;
            counts &= sum >= (is_full ? s.full : s.fast).visits - (is_full ? s.full : s.fast).visits * !!(flags[m] & PROVEN);
            // the root's value is the mean of its moves' and of its own first evaluation, but where solved leaves bound it
            if (at.moves && OthelloEndgame::empties(at) > 14) values &= fabs(expected / sum - value[m]) < 130. / sum + 0.1;
            if (is_full) counts &= sum - sum_early == s.full.visits - s.early_visits, priors &= fabs(share - 1) < 0.01, early += choices, prior += choices, full++;
            visits += choices, q += choices;
            if (m + 1 < end || !(flags[m] & PERFECT)) Othello::play(at, action[m]);
        }
        const size_t solves_from = solve;
        for (; solve < last_solve; solve++) {
            const int ply = f.get<uint8_t>("solve_ply")[solve], said = f.get<int8_t>("solve_margin")[solve];
            Othello::State s = ply < int(all.size()) ? all[ply] : at;
            const int mover = s.player;
            solves &= said == solver.solve(s.me, s.opp);
            for (int i = f.get<uint8_t>("solve_moves")[solve]; i > 0; i--) solves &= Othello::legal(s, *line), Othello::play(s, *line++);
            solves &= Othello::margin(s, mover) == said;
            ends.push_back(s), plies.push_back(ply);
        }
        if (!(flags[end - 1] & PERFECT)) ends.push_back(at), plies.push_back(end - first), solves &= Othello::over(at);
        for (size_t p = first, by = 0; p < end; p++) {
            // the next of them. The position before one that was solved a move later may have the one after
            while (by + 1 < ends.size() && plies[by] <= int(p - first)) by++;
            by += by + 1 < ends.size() && plies[by] == int(p - first) + 1 && to[p] != 1;
            const Othello::State& s = ends[by];
            distances &= to[p] == first + plies[by] - p;
            labels &= margin[p] == Othello::margin(s, player[p]) && f.get<uint64_t>("end_me")[p] == (s.player == player[p] ? s.me : s.opp) &&
                      f.get<uint64_t>("end_opp")[p] == (s.player == player[p] ? s.opp : s.me);
        }
        two += ends.size() == 2 && solves_from + 2 == last_solve;
        stopped += !!(flags[end - 1] & PERFECT);
    }
    check("each position is what the moves before it lead to", boards);
    check("moves are legal, the next one is the next one's, and those of perfect play are marked", moves);
    check("a solve has the exact margin, and its line leads there", solves);
    check("a position's label is from the solve that comes next", distances);
    check("margins and final boards are those the lines and games end on, from each player's side", labels);
    check("some games are solved twice", two);
    check("visits add up, and those of a search's first part are among them", counts);
    check("noisy priors add up to 1", priors);
    check("the moves' values are what the search's is the mean of", values);
    check("most games stop where they are solved, and some positions are a pass", stopped * 2 > int(f.rows("game_moves")) && passes);
    check("columns have a row for each of their kind", m == f.rows("me") && f.rows("margin_logits") == size_t(full) &&
              f.rows("visits") == size_t(visits - f.get<uint16_t>("visits")) && f.rows("early_q") == size_t(early - f.get<uint16_t>("early_visits")));
    check("a share of the searches is full", full > int(m) / 8 && full < int(m) / 2);
}

int main() {
    const std::string dir = std::filesystem::temp_directory_path() / ("dataset_test." + std::to_string(getpid()));
    std::filesystem::create_directories(dir);
    const std::vector<Param> tensors = file_tensors(Small::params(), Small::STATISTICS);
    Random random{5};
    std::vector<real_t> all = initial_weights(Small::params(), random);
    all.resize(all.size() + Small::STATISTICS), all.resize(all.size() + Small::STATISTICS, 1);
    write_weights(dir + "/small.weights", to_tensors(all, tensors));

    othello::GenerateSettings s;
    s.weights = dir + "/small.weights", s.file_games = 8, s.play_batch = 32, s.early_visits = 3;
    s.full = {.visits = 8, .noise = 0.25f, .prior_temperature = 1.5f, .value_scale = 6};
    s.fast = {.visits = 2, .prior_temperature = 1.5f, .value_scale = 6};
    s.choice = {.start = 0.5f, .end = 0.05f, .halflife = 8};
    s.endgame.solve_empties = 10, s.endgame.stop_low = 3, s.endgame.stop_high = 5, s.endgame.leaf_empties = 2;

    const std::string file = make(dir, s, 64, 4, "1", 1);
    check("other games beside it, in another order, on other threads", file == make(dir, s, 96, 2, "2 1", 1));
    const File first(file);
    check_games(first, s);
    s.early_visits = 5;
    const File other(make(dir, s, 64, 4, "1", 1));
    bool same = true;
    for (const char* column : {"action", "visits", "q", "search_value", "noisy_prior"}) same &= other.columns.at(column) == first.columns.at(column);
    check("a look at a search partway changes nothing of it", same && other.columns.at("early_visits") != first.columns.at("early_visits"));
    std::filesystem::remove_all(dir);
    printf(failed ? "%d checks FAILED\n" : "dataset: a file of 8 games is right, and the same twice\n", failed);
    return failed != 0;
}

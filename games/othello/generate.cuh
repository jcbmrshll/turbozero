// Makes a dataset: games that a network plays against itself, with all that its searches found (dataset.h, dataset.py).
//
// All that is random in a game follows from the seed and the game's number, and what its searches find depends on
// nothing but the game. So a file, which has the games of `file_games` numbers in a row, has the same bytes
// whoever makes it, whatever else is played beside them, and one that is lost can be made again. That holds for GPUs of
// one kind and the same `play_batch`. No game is left out, however long it takes.
//
// The moves are self-play's (core/selfplay.cuh), and so is where games are solved and stop (endgame.h). But each solve
// also gives a perfect line of play to the end, so that the final board is a real one.
#pragma once
#include <csignal>
#include <memory>

#include "../../core/exchange.h"
#include "../../core/gpu_idle.h"
#include "../../core/move_choice.h"
#include "../../core/search.cuh"
#include "dataset.h"
#include "endgame.h"

namespace othello {
struct GenerateSettings {
    std::string weights;   // the network's, a .weights file
    std::string dir;       // where the files go: 000012.games has the 13th
    std::string files;     // which to make, "0 1 2 5": those that are there already are left as they are
    int file_games = 4096;
    int seed = 1;
    int games = 2048;      // at once
    int play_batch = 1024;
    SearchOptions full, fast;
    float full_share = 0.25f;  // of the moves searched in full
    int early_visits = 256;    // of a full search, after which what it has found is kept too
    float max_gpu_idle = 0.1f;
    ByTemperature choice;
    OthelloEndgame endgame;
    Othello::Starts starts;  // without a file

    // Those that the data depends on are in the files
    std::vector<Setting> of_the_data() {
        std::vector<Setting> all = {{"seed", &seed, 0, 1e9}, {"file_games", &file_games, 1, 1e6},
                                    {"play_batch", &play_batch, 1, 1e6}, {"full_share", &full_share, 0, 1},
                                    {"early_visits", &early_visits, 1, 1e6}};
        for (auto [kind, search] : {std::pair{"full_", &full}, {"fast_", &fast}}) {
            const std::string k = kind;
            all.push_back({k + "visits", &search->visits, 1, 1e6});
            all.push_back({k + "noise", &search->noise, 0, 1});
            all.push_back({k + "noise_alpha", &search->noise_alpha, 0.001, 1000});
            all.push_back({k + "prior_temperature", &search->prior_temperature, 0.001, 1000});
            all.push_back({k + "value_scale", &search->value_scale, 0.001, 1e6});
        }
        all.push_back({"opening_share", &starts.openings, 0, 1});
        all.push_back({"opening_ood_only", &starts.opening_ood_only, 0, 1});
        all.push_back({"ggs_exclude_flipsight", &starts.ggs_exclude_flipsight, 0, 1});
        for (const Setting& s : choice.list()) all.push_back(s);
        for (const Setting& s : endgame.list()) all.push_back(s);
        return all;
    }
    std::vector<Setting> list() {
        std::vector<Setting> all = of_the_data();
        all.insert(all.end(), {{"weights", &weights}, {"dir", &dir}, {"files", &files}, {"games", &games, 2, 1e6},
                               {"max_gpu_idle", &max_gpu_idle, 0, 1}});
        return all;
    }
};

inline volatile std::sig_atomic_t generate_stopped = 0;

template <class N, class H>
class Generator {
  public:
    explicit Generator(const GenerateSettings& s, int threads = cpus())
        : s(s), search(s.games, s.play_batch, HEAD, 0, threads) {
        if (s.early_visits >= s.full.visits) throw std::runtime_error("early_visits must be fewer than full_visits");
        if (s.games % s.play_batch || s.games < 2 * s.play_batch) throw std::runtime_error("games must be twice play_batch, or more times that");
        // the most visits a root could have, as those before it are kept
        if (s.full.visits * 60 > UINT16_MAX) throw std::runtime_error("full_visits: a file has room for 1092 at most");
        const std::string file = read_file(s.weights);
        const std::vector<real_t> all = from_tensors(tensors_of(file, s.weights), s.weights, file_tensors(N::params(), N::STATISTICS));
        const size_t size = all.size() - 2 * N::STATISTICS;
        weights = device<real_t>(size), statistics = {device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
        to_device(weights, all.data(), size), to_device(statistics.mean, &all[size], N::STATISTICS);
        to_device(statistics.var, &all[size + N::STATISTICS], N::STATISTICS);
        for (const Setting& setting : this->s.of_the_data()) text += setting.name + " " + setting.text() + "\n";
        text += "weights_crc32 " + std::to_string(crc32(file.data(), file.size())) + "\n";
        search.endgame = s.endgame, search.whole_batches = true, search.set_network(weights, statistics);
        prepare(net, weights);
        for (int h = 0; h < H::COUNT; h++) outputs[h] = device<real_t>(size_t(s.play_batch) * H::OUTPUTS[h]);
        first = rest = s.full;
        first.visits = s.early_visits, rest.visits = s.full.visits - s.early_visits, rest.goes_on = true;
    }

    // Returns whether it made all: not if it was stopped or the GPU had too little to do (`verdict`)
    bool make() {
        std::filesystem::create_directories(s.dir);
        std::istringstream numbers(s.files);
        for (int n; numbers >> n;)
            if (!std::filesystem::exists(path(n))) wanted.push_back(n);
        if (!numbers.eof()) throw std::runtime_error("files: \"" + s.files + "\" isn't a list of numbers");
        printf("0/%zu files\n", wanted.size());
        playing.resize(s.games);
        for (int g = 0; g < s.games; g++) begin(g);
        const auto next = [&](int g, const SearchResult<Othello>* found) { return found ? searched(g, *found) : next_search(g); };
        meter.lap(), lap = seconds_now();
        search.begin(next);
        search.go_on(next, [&] {
            // with too few CPUs for the solves it plays less, and its memory doesn't grow
            const auto behind = [&] { return unsolved.size() > size_t(s.games) && !unsolved.front()->done; };
            if (behind()) search.threads.help_until([&] { return !behind() || generate_stopped; });
            while (!unsolved.empty() && unsolved.front()->done) unsolved.pop_front();
            write_whole();
            return watch() || generate_stopped;
        });
        if (generate_stopped || !verdict.empty()) return false;
        search.threads.help_until([&] { return std::all_of(unsolved.begin(), unsolved.end(), [](const auto& e) { return bool(e->done); }); });
        write_whole();
        return true;
    }
    std::string verdict;  // why it gave up
    int64_t deep = 0, moves = 0;  // positions written, searched in full and in all
    int64_t evaluated() const { return search.evaluated; }

  private:
    static constexpr int HEAD = value_head(H{});
    struct Choice {  // a legal move, as a search left it
        int visits;
        float value, prior;
    };
    struct Found {
        float value;
        std::vector<Choice> choices;
    };
    struct Move {  // a position searched, and the move made there
        Othello::State at;
        uint8_t flags;
        int action;
        Found found, early;  // the last for full searches
    };
    struct Ending {  // perfect play from a position to the end
        const Othello::State from;
        const int ply;
        int margin = 0;  // for the player to move there
        std::vector<uint8_t> line;
        Othello::State end{};
        std::atomic<bool> done = false;
        Ending(const Othello::State& from, int ply) : from(from), ply(ply) {}
    };
    struct Label {  // of the positions before number `before`, but for those with an earlier one
        size_t before;
        std::shared_ptr<Ending> ending;
    };
    struct Game {
        Othello::State start, at;
        Random same;  // what the endgame draws by
        int points = 0;
        bool full = false, has_early = false;
        Found early;
        std::vector<Move> moves;
        std::vector<Label> labels;
        std::pair<int, int> place{-1, 0};  // its file, and its number there. None if there are no more to play
    };
    struct Whole {  // a file whose games are being played
        std::vector<Game> games;
        int left;
    };
    // dataset.py has the same
    enum Flag : uint8_t { FULL = 1, NOISY = 2, PROVEN = 4, AFTER_SOLVE = 8, PERFECT = 16, NEXT_PERFECT = 32 };
    static constexpr uint8_t NO_MOVE = 255;

    std::string path(int file) const {
        char name[32];
        snprintf(name, sizeof name, "/%06d.games", file);
        return s.dir + name;
    }

    // Slot g's next game
    void begin(int g) {
        Game& game = playing[g] = {};
        if (next_file == wanted.size()) return;
        const int file = wanted[next_file], number = next_game;
        if (++next_game == s.file_games) next_game = 0, next_file++;
        if (!number) files[file] = {std::vector<Game>(s.file_games), s.file_games};
        game.place = {file, number};
        Random mixed{uint64_t(s.seed)};
        mixed.state = mixed.next() ^ (uint64_t(file) * s.file_games + number);
        Random& random = search.random(g) = {mixed.next()};
        game.same = {~random.state};
        game.start = game.at = s.starts.start(random);
        search.start(g, game.at);
    }
    const SearchOptions* next_search(int g) {
        Game& game = playing[g];
        if (game.place.first < 0) return nullptr;
        game.full = search.random(g).uniform() < s.full_share, game.has_early = false;
        return game.full ? &first : &s.fast;
    }
    Found look(int g, const SearchResult<Othello>& result) const {
        Found found{result.value, {}};
        search.tree(g).each_move([&](int, int visits, float value, float prior) { found.choices.push_back({visits, value, prior}); });
        return found;
    }

    const SearchOptions* searched(int g, const SearchResult<Othello>& result) {
        Game& game = playing[g];
        if (game.full && !std::exchange(game.has_early, true)) return game.early = look(g, result), &rest;
        const SearchOptions& by = game.full ? s.full : s.fast;
        const Othello::State at = game.at;
        Move move{at, 0, 0, look(g, result), std::exchange(game.early, {})};
        move.flags = (game.full ? FULL : 0) | (by.noise && move.found.choices.size() > 1 ? NOISY : 0) |
                     (search.tree(g).proven() ? PROVEN : 0) | (game.points ? AFTER_SOLVE : 0);
        const size_t before = game.moves.size();
        const Find find = s.endgame.find(at, game.points, game.same);
        game.points += find != Find::NOTHING;
        bool over = find == Find::END;
        if (find == Find::HERE) solve(game, before, at);
        if (over) {
            game.moves.push_back(std::move(move)), solve(game, before + 1, at, before);
        } else {
            move.action = s.choice.choose(result, int(before), at, search.random(g));
            Othello::play(game.at, move.action);
            search.advance(g, move.action);
            game.moves.push_back(std::move(move));
            over = Othello::over(game.at);
            if (find == Find::NEXT) over ? solve(game, before, at, before) : solve(game, before, game.at, before + 1);
        }
        if (over) {
            Whole& whole = files.at(game.place.first);
            whole.games[game.place.second] = std::move(game), whole.left--;
            begin(g);
        }
        return next_search(g);
    }
    void solve(Game& game, size_t before, const Othello::State& at) { solve(game, before, at, before); }
    void solve(Game& game, size_t before, const Othello::State& at, size_t ply) {
        if (before == (game.labels.empty() ? 0 : game.labels.back().before)) return;
        auto ending = std::make_shared<Ending>(at, int(ply));
        game.labels.push_back({before, ending}), unsolved.push_back(ending);
        search.threads.later(false, [ending] {
            static thread_local ::Solver solver;
            Ending& e = *ending;
            e.margin = solver.solve(e.from.me, e.from.opp), e.line = solver.line(e.from.me, e.from.opp, e.margin);
            e.end = e.from;
            for (int action : e.line) Othello::play(e.end, action);
            e.done = true;
        });
    }

    // Writes the files whose games are all over and solved
    void write_whole() {
        for (auto file = files.begin(); file != files.end();) {
            const std::vector<Game>& games = file->second.games;
            const bool whole = !file->second.left && std::all_of(games.begin(), games.end(), [](const Game& g) {
                return std::all_of(g.labels.begin(), g.labels.end(), [](const Label& l) { return bool(l.ending->done); });
            });
            if (!whole) {
                ++file;
                continue;
            }
            write(path(file->first), games);
            file = files.erase(file), written++;
            printf("%d/%zu files, %ld positions of %ld searched in full, %.0f evaluations each\n", written, wanted.size(), long(deep),
                   long(moves), double(search.evaluated) / deep);
        }
    }

    void write(const std::string& to, const std::vector<Game>& games) {
        std::vector<Othello::Input> positions;
        for (const Game& game : games)
            for (const Move& move : game.moves) positions.push_back(Othello::input(move.at));
        std::vector<float> logits(positions.size() * Othello::ACTIONS), margins(positions.size() * MARGIN_OUTPUTS), values(positions.size());
        answer(positions, logits, margins, values);
        Columns c;
        size_t row = 0;
        for (const Game& game : games) {
            add(c, "start_me", game.start.me), add(c, "start_opp", game.start.opp), add(c, "start_player", game.start.player);
            add(c, "game_moves", uint8_t(game.moves.size())), add(c, "game_solves", uint8_t(game.labels.size()));
            for (const Label& label : game.labels) {
                add(c, "solve_ply", uint8_t(label.ending->ply)), add(c, "solve_margin", int8_t(label.ending->margin));
                add(c, "solve_moves", uint8_t(label.ending->line.size()));
                for (uint8_t action : label.ending->line) add(c, "solve_line", action);
            }
            // A game that stopped goes on by perfect play, so its last position has a move too
            std::vector<uint8_t> actions;
            for (const Move& move : game.moves) actions.push_back(move.action);
            const bool stopped = !Othello::over(game.at);
            const size_t own = actions.size() - stopped;
            if (stopped) {
                const std::vector<uint8_t>& line = game.labels.back().ending->line;
                actions.pop_back(), actions.insert(actions.end(), line.begin(), line.end());
            }
            actions.push_back(NO_MOVE);
            size_t labelled = 0;
            for (size_t p = 0; p < game.moves.size(); p++, row++) {
                while (labelled < game.labels.size() && p >= game.labels[labelled].before) labelled++;
                const Ending* by = labelled < game.labels.size() ? game.labels[labelled].ending.get() : nullptr;
                const Othello::State& end = by ? by->end : game.at;
                const uint8_t flags = (p >= own ? PERFECT : 0) | (p + 1 >= own && actions[p + 1] != NO_MOVE ? NEXT_PERFECT : 0);
                const int to_outcome = (by ? by->ply : int(game.moves.size())) - int(p);
                write_move(c, game.moves[p], flags, actions[p], actions[p + 1], end, to_outcome, &logits[row * Othello::ACTIONS],
                           &margins[row * MARGIN_OUTPUTS], values[row]);
            }
        }
        write_columns(to, text, c);
    }

    void write_move(Columns& c, const Move& move, uint8_t flags, uint8_t action, uint8_t next, const Othello::State& end, int to_outcome,
                    const float* logits, const float* margins, float raw_value) {
        const Othello::State& at = move.at;
        const bool same = end.player == at.player;
        add(c, "me", at.me), add(c, "opp", at.opp), add(c, "legal", at.moves), add(c, "player", at.player);
        add(c, "flags", uint8_t(move.flags | flags)), add(c, "action", action), add(c, "next_action", next);
        add(c, "margin", int8_t(Othello::margin(end, at.player))), add(c, "moves_to_outcome", uint8_t(to_outcome));
        add(c, "end_me", same ? end.me : end.opp), add(c, "end_opp", same ? end.opp : end.me);
        std::vector<int> legal;
        for (int a = 0; a < Othello::ACTIONS; a++)
            if (Othello::legal(at, a)) legal.push_back(a);
        add(c, "raw_value", raw_value), write_search(c, "", move, move.found, legal, logits, raw_value);
        for (int a : legal) add(c, "logit", __half(logits[a]));
        if (!(move.flags & FULL)) return;
        write_search(c, "early_", move, move.early, legal, logits, raw_value);
        for (const Choice& choice : move.found.choices) add(c, "noisy_prior", __half(choice.prior));
        const std::vector<__half> half(margins, margins + MARGIN_OUTPUTS);
        add_row(c, "margin_logits", half.data(), half.size());
        deep++;
    }
    // A search's results, and how it differs from the network alone
    void write_search(Columns& c, const std::string& kind, const Move& move, const Found& found, const std::vector<int>& legal,
                      const float* logits, float raw_value) {
        constexpr double SPREAD = 1e-3;  // of the prior, evenly, so that a move it all but rules out costs a finite amount
        const std::vector<Choice>& all = found.choices;
        const double temperature = (move.flags & FULL ? s.full : s.fast).prior_temperature;
        size_t top = 0, raw_top = 0;
        double total = 0, visits = 0, kl = 0;
        for (size_t i = 0; i < all.size(); i++) {
            if (all[i].visits > all[top].visits) top = i;
            if (logits[legal[i]] > logits[legal[raw_top]]) raw_top = i;
            visits += all[i].visits;
        }
        for (int a : legal) total += exp((logits[a] - logits[legal[raw_top]]) / temperature);
        for (size_t i = 0; i < all.size(); i++) {
            const double prior = exp((logits[legal[i]] - logits[legal[raw_top]]) / temperature) / total, share = all[i].visits / visits;
            if (share > 0) kl += share * log(share / ((1 - SPREAD) * prior + SPREAD / all.size()));
            add(c, kind + "visits", uint16_t(all[i].visits)), add(c, kind + "q", __half(all[i].value));
        }
        const float lost = all[raw_top].visits ? all[top].value - all[raw_top].value : 0;
        add(c, kind + "search_value", found.value);
        add(c, kind + "search_loss", __half(std::max(lost, 0.f)));
        add(c, kind + "search_shift", __half(fabsf(found.value - raw_value)));
        add(c, kind + "policy_kl", __half(float(std::max(kl, 0.))));
        add(c, kind + "top_action", uint8_t(legal[top]));
        if (kind.empty()) add(c, "raw_top_action", uint8_t(legal[raw_top])), moves++;
    }

    // The network's own outputs, in batches of the size the search has
    void answer(const std::vector<Othello::Input>& positions, std::vector<float>& logits, std::vector<float>& margins, std::vector<float>& values) {
        std::vector<Othello::Input> batch(s.play_batch);
        for (size_t from = 0; from < positions.size(); from += batch.size()) {
            const size_t count = std::min(batch.size(), positions.size() - from);
            std::copy_n(&positions[from], count, batch.begin());
            to_device(inputs, batch.data(), batch.size());
            {
                const GpuWork work;
                net.forward(Mode::PLAY, weights, statistics, inputs, int(batch.size()), outputs);
            }
            const std::vector<real_t> policy = to_host(outputs[0], count * Othello::ACTIONS), margin = to_host(outputs[HEAD], count * MARGIN_OUTPUTS);
            std::copy(policy.begin(), policy.end(), &logits[from * Othello::ACTIONS]);
            std::copy(margin.begin(), margin.end(), &margins[from * MARGIN_OUTPUTS]);
            for (size_t i = 0; i < count; i++) values[from + i] = value_of(H{}, &margin[i * MARGIN_OUTPUTS]);
        }
    }
    static constexpr int MARGIN_OUTPUTS = H::OUTPUTS[HEAD];
    template <class... Head>
    static float value_of(Heads<Head...>, const real_t* output) {
        float value = 0;
        int h = 0;
        auto one = [&]<class One>() {
            if constexpr (HasValue<One>)
                if (h == HEAD) value = One::value(output);
            h++;
        };
        (one.template operator()<Head>(), ...);
        return value;
    }

    // Each half minute: whether the GPU has enough to do. True if it has to end. The last games don't count
    bool watch() {
        constexpr double LAP = 30;
        if (seconds_now() - lap < LAP || next_file == wanted.size()) return false;
        lap = seconds_now();
        const Usage used = meter.lap();
        idle.begin(++laps, false);
        idle.look("this machine", {{"seconds", used.seconds}, {"gpu_busy_seconds", used.gpu}, {"cpus", cpus()},
                                   {"leaf_wait_seconds", search.held - held}, {"cores_needed", cores_needed(used.cpu, used.gpu)}},
                  s.max_gpu_idle);
        printf("%.0f evaluations/s, the GPU idle %.1f%%, %.1f cores busy\n", (search.evaluated - counted) / used.seconds,
               100 * (1 - used.gpu / used.seconds), used.cpu / used.seconds);
        fputs(idle.warnings.c_str(), stderr);
        held = search.held, counted = search.evaluated, verdict = idle.verdict;
        return !verdict.empty();
    }

    GenerateSettings s;
    SearchOptions first, rest;  // the two parts of a full search
    std::string text;           // the settings, as a file has them
    Search<Othello, N, H, OthelloEndgame> search;
    N net{s.play_batch, Mode::PLAY};
    real_t* weights;
    Statistics statistics;
    Othello::Input* inputs = device<Othello::Input>(s.play_batch);
    real_t* outputs[H::COUNT];
    std::vector<int> wanted;  // the files to make
    size_t next_file = 0;     // of those: where the next game to begin belongs
    int next_game = 0, written = 0;
    std::vector<Game> playing;
    std::map<int, Whole> files;
    std::deque<std::shared_ptr<Ending>> unsolved;  // the oldest first
    Meter meter;
    IdleWatch idle;
    int laps = 0;
    double lap = 0, held = 0;
    int64_t counted = 0;
};

// The program: 0 if it made all the files, 3 if the GPU had too little to do, 1 for an error or if it was stopped
template <class N, class H>
int generate(int argc, char** argv, GenerateSettings settings) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    for (int signal : {SIGTERM, SIGINT}) std::signal(signal, [](int) { generate_stopped = 1; });
    try {
        const std::vector<Setting> all = settings.list();
        for (int i = 1; i < argc || argc == 1; i += 2) {
            std::string name = argc == 1 ? "" : argv[i];
            if (!name.starts_with("--") || i + 1 == argc) {
                printf("usage: %s --weights FILE --dir DIRECTORY --files \"0 1 2\" [--NAME VALUE ...]\n\n", argv[0]);
                for (const Setting& s : all) printf("%s %s\n", s.name.c_str(), s.text().c_str());
                return 2;
            }
            name.erase(0, 2);
            std::replace(name.begin(), name.end(), '-', '_');
            const auto s = std::find_if(all.begin(), all.end(), [&](const Setting& s) { return s.name == name; });
            if (s == all.end()) throw std::runtime_error("no setting is named " + name);
            s->set(argv[i + 1]);
        }
        if (!solver::Network::fetched()) throw std::runtime_error("the lines of play depend on the solver's network: run games/othello/fetch.sh");
        Generator<N, H> generator(settings);
        if (generator.make()) return 0;
        const std::string why = generator.verdict.empty() ? "stopped" : generator.verdict;
        replace_file(settings.dir + "/status", why);  // for whoever started it
        fprintf(stderr, "%s\n", why.c_str());
        return generator.verdict.empty() ? 1 : 3;
    } catch (const std::exception& e) {
        fprintf(stderr, "%s: %s\n", argv[0], e.what());
        return 1;
    }
}
}  // namespace othello

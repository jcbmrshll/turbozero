// Self-play dataset generator from a frozen checkpoint.
// Generates an exact number of games (zero short-game bias), deterministically seeded per game_id
// so PCR and no-PCR datasets play from the exact same starting positions, and captures a zero-cost
// 32-visit snapshot inside 128-visit searches via keep_root_priors.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../../../core/clock.h"
#include "../../../core/files.h"
#include "../../../core/move_choice.h"
#include "../../../core/search.cuh"
#include "../12x128/margin.cuh"
#include "../endgame.h"
#include "record.h"

namespace othello::offline {

struct GenerateConfig {
    std::string weights_path;
    std::string out_path;
    int games = 200000;
    int parallel = 4096;
    int play_batch = 1024;
    int full_visits = 128;
    int fast_visits = 32;
    int snapshot_visits = 32;
    float full_share = 0.25f;
    float noisy_share = -1.f;  // <0: match full_share
    float full_noise = 0.25f;
    float fast_noise = 0.f;
    float prior_temperature = 1.5f;
    float value_scale = 6.f;
    int seed = 1;
    OthelloEndgame endgame{};
};

inline uint64_t game_seed_of(int seed, uint32_t game_id) {
    uint64_t z = uint64_t(seed) * 0x9e3779b97f4a7c15ULL ^ (uint64_t(game_id) + 1) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ z >> 27) * 0x94d049bb133111ebULL;
    return z ^ z >> 31;
}

template <class N>
DatasetHeader generate_dataset(const GenerateConfig& cfg) {
    const float eff_noisy_share = cfg.noisy_share < 0.f ? cfg.full_share : cfg.noisy_share;

    // Load frozen weights + statistics
    const auto in_files = file_tensors(N::params(), N::STATISTICS);
    const std::vector<real_t> all = from_tensors(read_weights(cfg.weights_path), cfg.weights_path, in_files);
    const size_t wsize = all.size() - 2 * N::STATISTICS;
    real_t* gpu_weights = device<real_t>(wsize);
    const Statistics stats{device<real_t>(N::STATISTICS), device<real_t>(N::STATISTICS)};
    to_device(gpu_weights, all.data(), wsize);
    to_device(stats.mean, all.data() + wsize, N::STATISTICS);
    to_device(stats.var, all.data() + wsize + N::STATISTICS, N::STATISTICS);

    const int active_slots = std::min(cfg.parallel, cfg.games);
    Search<Othello, N, GameHeads, OthelloEndgame> search(active_slots, std::min(cfg.play_batch, active_slots),
                                                         value_head(GameHeads{}), uint64_t(cfg.seed), cpus());
    search.endgame = cfg.endgame;
    search.set_network(gpu_weights, stats);
    Solves<Othello, OthelloEndgame> solves(search.threads, false);
    const ByTemperature choice{0, 0};

    // Build the fixed SearchOptions variants so returned pointers stay valid.
    auto make_opts = [&](int visits, float noise, bool keep_priors) {
        SearchOptions o{};
        o.visits = visits;
        o.noise = noise;
        o.noise_alpha = 0.3f;
        o.prior_temperature = cfg.prior_temperature;
        o.value_scale = cfg.value_scale;
        o.keep_root_priors = keep_priors;
        return o;
    };
    const bool do_snap = cfg.snapshot_visits > 0 && cfg.snapshot_visits < cfg.full_visits;
    const SearchOptions opt_full_noisy_1 = make_opts(do_snap ? cfg.snapshot_visits : cfg.full_visits, cfg.full_noise, false);
    const SearchOptions opt_full_noisy_2 = make_opts(cfg.full_visits - cfg.snapshot_visits, cfg.full_noise, true);
    const SearchOptions opt_full_clean_1 = make_opts(do_snap ? cfg.snapshot_visits : cfg.full_visits, cfg.fast_noise, false);
    const SearchOptions opt_full_clean_2 = make_opts(cfg.full_visits - cfg.snapshot_visits, cfg.fast_noise, true);
    const SearchOptions opt_fast_noisy = make_opts(cfg.fast_visits, cfg.full_noise, false);
    const SearchOptions opt_fast_clean = make_opts(cfg.fast_visits, cfg.fast_noise, false);

    struct Found {
        size_t before;
        int moves;
        Solves<Othello, OthelloEndgame>::Ticket solve;
    };
    struct PendingMove {
        Othello::State state;
        MoveRecord rec;
    };
    struct Slot {
        uint32_t game_id = 0;
        bool active = false;
        Othello::State state{};
        Random same{};
        int ply = 0;
        int points = 0;
        bool is_full = false;
        bool is_noisy = false;
        bool waiting_stage2 = false;
        SearchResult<Othello> snap{};
        std::vector<PendingMove> moves;
        std::vector<Found> found;
        bool solved() const {
            return std::all_of(found.begin(), found.end(), [](const Found& f) { return bool(f.solve->done); });
        }
    };

    uint32_t next_game_id = 0;
    auto start_game = [&](int g, Slot& slot) -> bool {
        if (int(next_game_id) >= cfg.games) {
            slot.active = false;
            return false;
        }
        slot = Slot{};
        slot.game_id = next_game_id++;
        slot.active = true;
        Random start_rng{game_seed_of(cfg.seed, slot.game_id)};
        slot.state = Othello::start(start_rng);
        slot.same = Random{~start_rng.state};
        search.random(g) = Random{start_rng.next()};
        search.start(g, slot.state);
        return true;
    };

    std::vector<Slot> slots(active_slots);
    for (int g = 0; g < active_slots; g++) start_game(g, slots[g]);

    std::filesystem::create_directories(std::filesystem::path(cfg.out_path).parent_path());
    const std::string tmp_path = cfg.out_path + ".part";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot open output: " + tmp_path);

    DatasetHeader header{};
    memcpy(header.magic, MAGIC, sizeof(MAGIC));
    header.version = VERSION;
    header.record_bytes = sizeof(MoveRecord);
    header.games = uint64_t(cfg.games);
    header.moves = 0;
    header.full_visits = cfg.full_visits;
    header.fast_visits = cfg.fast_visits;
    header.snapshot_visits = do_snap ? cfg.snapshot_visits : 0;
    header.seed = cfg.seed;
    header.full_share = cfg.full_share;
    header.noisy_share = eff_noisy_share;
    header.full_noise = cfg.full_noise;
    header.fast_noise = cfg.fast_noise;
    header.prior_temperature = cfg.prior_temperature;
    header.value_scale = cfg.value_scale;
    header.solve_empties = cfg.endgame.solve_empties;
    header.stop_low = cfg.endgame.stop_low;
    header.stop_high = cfg.endgame.stop_high;
    header.leaf_empties = cfg.endgame.leaf_empties;
    header.solve_later = cfg.endgame.solve_later;
    out.write(reinterpret_cast<const char*>(&header), sizeof(DatasetHeader));

    std::vector<Slot> ended;
    uint64_t games_written = 0, moves_written = 0;
    uint64_t last_reported = 0;
    const double t0 = seconds_now();
    printf("0/%d games\n", cfg.games), fflush(stdout);

    auto flush_solved = [&](bool wait_all) {
        if (wait_all) {
            search.threads.help_until([&] {
                return std::all_of(ended.begin(), ended.end(), [](const Slot& s) { return s.solved(); });
            });
        }
        const auto rest = std::stable_partition(ended.begin(), ended.end(), [](const Slot& s) { return s.solved(); });
        for (auto it = ended.begin(); it != rest; ++it) {
            Slot& game = *it;
            size_t p = 0;
            auto finalize = [&](size_t to, const Othello::State& end_state, int end_moves) {
                for (; p < to; p++) {
                    MoveRecord& r = game.moves[p].rec;
                    r.outcome_margin = int8_t(Othello::margin(end_state, r.player));
                    r.moves_to_outcome = uint8_t(std::min(std::max(0, end_moves - int(r.ply)), 255));
                }
            };
            for (const Found& f : game.found) finalize(f.before, f.solve->end, f.moves);
            finalize(game.moves.size(), game.state, game.ply);
            for (const PendingMove& pm : game.moves) out.write(reinterpret_cast<const char*>(&pm.rec), sizeof(MoveRecord));
            moves_written += game.moves.size();
            games_written++;
        }
        ended.erase(ended.begin(), rest);
        if (games_written - last_reported >= 2000 || games_written == uint64_t(cfg.games)) {
            last_reported = games_written;
            printf("%llu/%d games\n", (unsigned long long)games_written, cfg.games), fflush(stdout);
        }
    };

    auto solve_prefix = [&](Slot& game, size_t before, const Othello::State& at, int at_moves) {
        if (before == (game.found.empty() ? 0 : game.found.back().before)) return;
        game.found.push_back({before, at_moves, solves.ask(at)});
    };

    auto next_move_opts = [&](int g) -> const SearchOptions* {
        Slot& game = slots[g];
        if (!game.active) return nullptr;
        const float u = search.random(g).uniform();
        game.is_full = (cfg.full_share >= 1.f) || (u < cfg.full_share);
        if (cfg.noisy_share < 0.f || std::fabs(eff_noisy_share - cfg.full_share) < 1e-6f) {
            game.is_noisy = game.is_full;
        } else {
            game.is_noisy = (eff_noisy_share >= 1.f) || (u < eff_noisy_share);
        }
        game.waiting_stage2 = game.is_full && do_snap;
        if (game.is_full) return game.is_noisy ? &opt_full_noisy_1 : &opt_full_clean_1;
        return game.is_noisy ? &opt_fast_noisy : &opt_fast_clean;
    };

    auto build_record = [&](const Slot& game, const SearchResult<Othello>& final_res, const SearchResult<Othello>& fast_res,
                            int action_played) {
        MoveRecord r{};
        r.input = Othello::input(game.state);
        float total = 0.f;
        for (int a = 0; a < Othello::ACTIONS; a++) {
            total += float(final_res.visits[a]);
            r.legal[a / 8] |= uint8_t(Othello::legal(game.state, a) << (a % 8));
        }
        if (total > 0.f)
            for (int a = 0; a < Othello::ACTIONS; a++) r.policy[a] = float(final_res.visits[a]) / total;
        r.flags = uint8_t((game.is_full ? FLAG_FULL : 0) | (game.is_noisy ? FLAG_NOISY : 0) |
                          (final_res.proven ? FLAG_PROVEN : 0) | (game.points > 0 ? FLAG_AFTER_SOLVE : 0));
        r.action = uint8_t(action_played);
        r.ply = uint8_t(std::min(game.ply, 255));
        r.player = uint8_t(game.state.player);
        r.raw_top_action = final_res.raw_top_action;
        r.game_id = game.game_id;
        r.search_value = final_res.value;
        r.raw_value = final_res.raw_value;
        r.search_loss = final_res.loss;
        r.search_shift = final_res.shift;
        r.policy_kl = final_res.policy_kl;
        r.fast_value = fast_res.value;
        r.fast_loss = fast_res.loss;
        r.fast_shift = fast_res.shift;
        r.fast_kl = fast_res.policy_kl;
        r.fast_top_action = fast_res.best_action;
        r.search_top_action = final_res.best_action;
        return r;
    };

    search.run([&](int g, const SearchResult<Othello>* found) -> const SearchOptions* {
        Slot& game = slots[g];
        if (!found) return next_move_opts(g);
        if (game.waiting_stage2) {
            game.snap = *found;
            game.waiting_stage2 = false;
            return game.is_noisy ? &opt_full_noisy_2 : &opt_full_clean_2;
        }
        const SearchResult<Othello>& fast_res = (game.is_full && do_snap) ? game.snap : *found;
        const Othello::State at = game.state;
        const size_t before = game.moves.size();
        const Find find = cfg.endgame.find(at, game.points, game.same);
        const int action = (find == Find::END) ? int(found->best_action) : choice.choose(*found, game.ply, at, search.random(g));
        game.moves.push_back({at, build_record(game, *found, fast_res, action)});
        game.points += find != Find::NOTHING;
        if (find == Find::HERE) solve_prefix(game, before, at, game.ply);
        if (find == Find::END) {
            solve_prefix(game, game.moves.size(), at, game.ply);
        } else {
            game.ply++;
            Othello::play(game.state, action);
            const bool over = Othello::over(game.state);
            if (find == Find::NEXT) solve_prefix(game, before, over ? at : game.state, game.ply - over);
            if (!over) {
                search.advance(g, action);
                return next_move_opts(g);
            }
        }
        ended.push_back(std::move(game));
        if (ended.size() >= 256) flush_solved(false);
        return start_game(g, slots[g]) ? next_move_opts(g) : nullptr;
    });

    flush_solved(true);
    header.moves = moves_written;
    out.seekp(0);
    out.write(reinterpret_cast<const char*>(&header), sizeof(DatasetHeader));
    out.close();
    if (!out) throw std::runtime_error("failed writing dataset: " + tmp_path);
    std::filesystem::rename(tmp_path, cfg.out_path);

    const double elapsed = seconds_now() - t0;
    printf("generated %llu games (%llu moves, %.2f moves/game) in %.1f s (%.0f games/s, %.0f evals/s) -> %s\n",
           (unsigned long long)games_written, (unsigned long long)moves_written,
           double(moves_written) / std::max<uint64_t>(1, games_written), elapsed, double(games_written) / elapsed,
           double(search.evaluated) / elapsed, cfg.out_path.c_str());
    return header;
}

}  // namespace othello::offline

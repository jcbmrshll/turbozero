// Multi-dataset loader and Track 4 controls for Othello `.games` distillation:
//   - Multiple dataset directories/files with configurable mix ratios (--data dirA:0.5,dirB:0.5)
//   - Per-source opening filter by what each game starts at (--data dirA:0.45:ood,dirB:0.55)
//   - Game-grouped train/holdout split (--holdout-games / --holdout-shards; zero game leakage)
//   - Deep-only vs all-positions (--all-positions 0|1) and optional solve-line positions (--include-solve-lines 0|1)
//   - Canonical 8-fold symmetry deduplication / occurrence cap (--dedup-cap N)
//   - Sampling / weighting controls (uniform, disagreement, close |margin|<=8, or combined; CDF sampling or loss weight)
//   - Random 8-fold dihedral symmetry augmentation during batching
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../../../core/clock.h"
#include "../opening_filter.h"
#include "reader.h"

namespace othello::distill {

// Which games of a source are used, by the class of the position each starts at (opening_filter.h).
enum class OpeningFilter : uint8_t { ALL, OOD, HARD_OOD, SOFT_OOD, IN_DIST, NON_FLIPSIGHT };
constexpr const char* OPENING_FILTERS[] = {"all", "ood", "hard_ood", "soft_ood", "in_dist", "non_flipsight"};

inline bool keeps(OpeningFilter filter, OpeningClass c) {
    switch (filter) {
        case OpeningFilter::OOD: return c != OpeningClass::IN_DIST;
        case OpeningFilter::HARD_OOD: return c == OpeningClass::HARD_OOD;
        case OpeningFilter::SOFT_OOD: return c == OpeningClass::SOFT_OOD;
        case OpeningFilter::IN_DIST: return c == OpeningClass::IN_DIST;
        default: return true;
    }
}

struct DataSourceSpec {
    std::string path;
    double ratio = 1.0;
    OpeningFilter filter = OpeningFilter::ALL;
};

inline std::string expand_user(const std::string& path) {
    if (path.size() >= 2 && path[0] == '~' && path[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home) return std::string(home) + path.substr(1);
    }
    return path;
}

// Takes ":0.5" off the end of `item`, if it ends in a number.
inline bool take_ratio(std::string& item, double& ratio) {
    const size_t colon = item.rfind(':');
    if (colon == std::string::npos || colon + 1 == item.size()) return false;
    char* end = nullptr;
    const double value = std::strtod(item.c_str() + colon + 1, &end);
    if (*end || !std::isfinite(value)) return false;
    item.resize(colon), ratio = value;
    return true;
}

// Parses "dirA:0.5,dirB:0.5" or "dirA" (100%) or "file.games" into normalized DataSourceSpecs. Each may end in an
// opening filter, "dirA:0.45:ood" or "dirA:ood". Any other ending is part of the path, but after a ratio it is refused.
inline std::vector<DataSourceSpec> parse_data_specs(const std::string& raw) {
    if (raw.empty()) throw std::runtime_error("--data cannot be empty");
    std::vector<DataSourceSpec> specs;
    size_t start = 0;
    while (start <= raw.size()) {
        size_t comma = raw.find(',', start);
        if (comma == std::string::npos) comma = raw.size();
        std::string item = raw.substr(start, comma - start);
        start = comma + 1;
        if (item.empty()) continue;

        DataSourceSpec sp;
        std::string rest = item;
        if (const size_t colon = item.rfind(':'); colon != std::string::npos) {
            const std::string last = item.substr(colon + 1);
            const auto* known = std::find(std::begin(OPENING_FILTERS), std::end(OPENING_FILTERS), last);
            std::string before = item.substr(0, colon);
            double ratio;
            if (known != std::end(OPENING_FILTERS)) {
                sp.filter = OpeningFilter(known - OPENING_FILTERS), rest = before;
            } else if (std::string number = item; !take_ratio(number, ratio) && take_ratio(before, ratio) &&
                                                  !std::filesystem::exists(expand_user(item))) {
                throw std::runtime_error("unknown opening filter \"" + last + "\" in --data " + item +
                                         " (expected all|ood|hard_ood|soft_ood|in_dist)");
            }
        }
        take_ratio(rest, sp.ratio);
        sp.path = expand_user(rest);
        if (!(sp.ratio > 0.0)) throw std::runtime_error("data mix ratio must be positive: " + item);
        specs.push_back(std::move(sp));
    }
    if (specs.empty()) throw std::runtime_error("--data has no valid entries");
    double sum = 0.0;
    for (const auto& s : specs) sum += s.ratio;
    for (auto& s : specs) s.ratio /= sum;
    return specs;
}

using othello::canonical_board;

// Compact open-addressed exact hash table mapping canonical (me, opp) -> occurrence count.
// Uses (0, 0) as the empty sentinel (valid Othello boards always have >= 4 discs).
class CanonicalBoardCounter {
  public:
    explicit CanonicalBoardCounter(size_t initial_capacity = 1024) {
        size_t cap = 16;
        while (cap < initial_capacity) cap <<= 1;
        slots_.resize(cap);
    }

    uint32_t increment(const Othello::Input& canon) {
        if ((size_ + 1) * 10 >= slots_.size() * 7) rehash(slots_.size() * 2);
        const uint64_t h = hash_board(canon.me, canon.opp);
        const size_t mask = slots_.size() - 1;
        size_t idx = size_t(h) & mask;
        while (true) {
            Slot& s = slots_[idx];
            if (s.me == 0 && s.opp == 0) {
                s.me = canon.me;
                s.opp = canon.opp;
                s.count = 1;
                size_++;
                return 1;
            }
            if (s.me == canon.me && s.opp == canon.opp) return ++s.count;
            idx = (idx + 1) & mask;
        }
    }

    size_t unique_count() const { return size_; }

  private:
    struct Slot {
        uint64_t me = 0;
        uint64_t opp = 0;
        uint32_t count = 0;
    };

    static uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint64_t hash_board(uint64_t me, uint64_t opp) {
        return splitmix64(me ^ splitmix64(opp));
    }

    void rehash(size_t new_cap) {
        std::vector<Slot> next(new_cap);
        const size_t mask = new_cap - 1;
        for (const Slot& s : slots_) {
            if (s.me == 0 && s.opp == 0) continue;
            size_t idx = size_t(hash_board(s.me, s.opp)) & mask;
            while (next[idx].me != 0 || next[idx].opp != 0) idx = (idx + 1) & mask;
            next[idx] = s;
        }
        slots_.swap(next);
    }

    std::vector<Slot> slots_;
    size_t size_ = 0;
};

// Exact endgame position replayed along a game's `solve_line`.
struct SolvePosition {
    uint64_t me = 0;
    uint64_t opp = 0;
    uint64_t legal = 0;
    uint64_t end_me = 0;
    uint64_t end_opp = 0;
    uint64_t game_uid = 0;
    uint32_t source_idx = 0;
    uint8_t player = 0;
    uint8_t flags = 0;
    uint8_t action = 0;
    uint8_t next_action = NO_MOVE;
    int8_t margin = 0;
    uint8_t moves_to_outcome = 0;
};

// Zero-copy view of one loaded position (backed either by a memory-mapped GamesShard or a SolvePosition).
// Extension hooks (Track 2 AuxHook, Track 3 TargetBuilder) receive this to inspect any column on demand.
struct RowView {
    const GamesShard* shard = nullptr;
    uint32_t pos_idx = 0;
    const SolvePosition* solve = nullptr;
    uint32_t source_idx = 0;
    uint64_t game_uid = 0;

    bool is_solve_line() const { return solve != nullptr; }
    bool has_column(const char* name) const { return !solve && shard && shard->has_column(name); }

    uint64_t me() const { return solve ? solve->me : shard->col<uint64_t>("me")[pos_idx]; }
    uint64_t opp() const { return solve ? solve->opp : shard->col<uint64_t>("opp")[pos_idx]; }
    Othello::Input input() const { return {me(), opp()}; }
    uint64_t legal() const { return solve ? solve->legal : shard->col<uint64_t>("legal")[pos_idx]; }
    uint8_t player() const { return solve ? solve->player : shard->col<uint8_t>("player")[pos_idx]; }
    uint8_t flags() const { return solve ? solve->flags : shard->col<uint8_t>("flags")[pos_idx]; }
    uint8_t action() const { return solve ? solve->action : shard->col<uint8_t>("action")[pos_idx]; }
    uint8_t next_action() const { return solve ? solve->next_action : shard->col<uint8_t>("next_action")[pos_idx]; }
    int8_t margin() const { return solve ? solve->margin : shard->col<int8_t>("margin")[pos_idx]; }
    uint8_t moves_to_outcome() const {
        return solve ? solve->moves_to_outcome : shard->col<uint8_t>("moves_to_outcome")[pos_idx];
    }
    uint64_t end_me() const { return solve ? solve->end_me : shard->col<uint64_t>("end_me")[pos_idx]; }
    uint64_t end_opp() const { return solve ? solve->end_opp : shard->col<uint64_t>("end_opp")[pos_idx]; }

    float raw_value() const { return solve ? float(solve->margin) : shard->col<float>("raw_value")[pos_idx]; }
    float search_value() const { return solve ? float(solve->margin) : shard->col<float>("search_value")[pos_idx]; }
    float search_loss() const { return solve ? 0.0f : shard->f2_at("search_loss", pos_idx); }
    float search_shift() const { return solve ? 0.0f : shard->f2_at("search_shift", pos_idx); }
    float policy_kl() const { return solve ? 0.0f : shard->f2_at("policy_kl", pos_idx); }

    bool is_deep() const { return !solve && (flags() & FLAG_FULL) != 0; }
    int32_t deep_idx() const { return solve ? -1 : shard->deep_index(pos_idx); }

    float early_search_value() const {
        const int32_t d = deep_idx();
        return d >= 0 ? shard->col<float>("early_search_value")[d] : search_value();
    }
    float early_search_loss() const {
        const int32_t d = deep_idx();
        return d >= 0 ? shard->f2_at("early_search_loss", size_t(d)) : search_loss();
    }
    float early_search_shift() const {
        const int32_t d = deep_idx();
        return d >= 0 ? shard->f2_at("early_search_shift", size_t(d)) : search_shift();
    }
    float early_policy_kl() const {
        const int32_t d = deep_idx();
        return d >= 0 ? shard->f2_at("early_policy_kl", size_t(d)) : policy_kl();
    }

    // Trajectory helpers (valid when !is_solve_line()).
    uint32_t game_start() const { return solve ? 0 : shard->game_start(shard->pos_game(pos_idx)); }
    uint32_t game_end() const { return solve ? 0 : shard->game_end(shard->pos_game(pos_idx)); }
    uint32_t ply() const { return solve ? 0 : pos_idx - game_start(); }
    uint64_t next_legal(bool& available) const {
        if (!solve && shard && pos_idx + 1 < game_end()) {
            available = true;
            return shard->col<uint64_t>("legal")[pos_idx + 1];
        }
        available = false;
        return 0ULL;
    }

    // Zero-copy sparse move column pointers for non-solve rows (length == legal_move_count(legal())).
    const uint16_t* sparse_visits() const {
        return solve ? nullptr : shard->col<uint16_t>("visits") + shard->move_offset(pos_idx);
    }
    const uint16_t* sparse_early_visits() const {
        const int32_t d = deep_idx();
        return d >= 0 ? shard->col<uint16_t>("early_visits") + shard->deep_move_offset(size_t(d)) : nullptr;
    }
    const uint16_t* sparse_q_f2() const {
        return solve ? nullptr : shard->col<uint16_t>("q") + shard->move_offset(pos_idx);
    }
    const uint16_t* sparse_early_q_f2() const {
        const int32_t d = deep_idx();
        return d >= 0 ? shard->col<uint16_t>("early_q") + shard->deep_move_offset(size_t(d)) : nullptr;
    }
    const uint16_t* sparse_logit_f2() const {
        return solve ? nullptr : shard->col<uint16_t>("logit") + shard->move_offset(pos_idx);
    }
    const uint16_t* sparse_noisy_prior_f2() const {
        const int32_t d = deep_idx();
        return d >= 0 ? shard->col<uint16_t>("noisy_prior") + shard->deep_move_offset(size_t(d)) : nullptr;
    }

    // Dense legal-move arrays of length 65 (index 64 = pass).
    uint32_t dense_visit_policy(float out[Othello::ACTIONS]) const {
        if (solve) {
            std::fill_n(out, Othello::ACTIONS, 0.0f);
            out[solve->action] = 1.0f;
            return 1;
        }
        return shard->dense_visit_policy(pos_idx, out);
    }
    void dense_visits(float out[Othello::ACTIONS]) const {
        if (solve) {
            std::fill_n(out, Othello::ACTIONS, 0.0f);
            out[solve->action] = 1.0f;
            return;
        }
        shard->dense_visits(pos_idx, out);
    }
    void dense_logit(float out[Othello::ACTIONS], float fill = 0.0f) const {
        if (solve) {
            std::fill_n(out, Othello::ACTIONS, fill);
            return;
        }
        shard->dense_logit(pos_idx, out, fill);
    }
    void dense_q(float out[Othello::ACTIONS], float fill = NAN) const {
        if (solve) {
            std::fill_n(out, Othello::ACTIONS, fill);
            out[solve->action] = float(solve->margin);
            return;
        }
        shard->dense_q(pos_idx, out, fill);
    }
    void dense_early_visits(float out[Othello::ACTIONS]) const {
        if (solve) {
            std::fill_n(out, Othello::ACTIONS, 0.0f);
            return;
        }
        shard->dense_early_visits(pos_idx, out);
    }
    void dense_early_q(float out[Othello::ACTIONS], float fill = NAN) const {
        if (solve) {
            std::fill_n(out, Othello::ACTIONS, fill);
            return;
        }
        shard->dense_early_q(pos_idx, out, fill);
    }
    void dense_noisy_prior(float out[Othello::ACTIONS], float fill = 0.0f) const {
        if (solve) {
            std::fill_n(out, Othello::ACTIONS, fill);
            return;
        }
        shard->dense_noisy_prior(pos_idx, out, fill);
    }
    void margin_logits(float out[65]) const {
        if (solve) {
            std::fill_n(out, 65, 0.0f);
            return;
        }
        shard->margin_logits(pos_idx, out);
    }
};

struct LoaderConfig {
    std::string data;                       // "dirA:0.5:ood,dirB:0.5" or "dirA" or "path/to/000000.games"
    int max_shards = 0;                     // cap shards per source (0 = all)
    int holdout_games = 0;                  // trailing games per source held out for validation
    int holdout_shards = 0;                 // trailing shards per source held out (overrides holdout_games if > 0)
    int max_holdout = 16384;                // cap total holdout positions evaluated (0 = unlimited)
    bool all_positions = false;             // false = FULL (deep) positions only; true = all positions
    bool include_solve_lines = false;       // true = also replay exact positions along solve_line
    int dedup_cap = 0;                      // 0 = no dedup; N >= 1 = keep at most N per canonical 8-fold board
    std::string sample_mode = "uniform";    // uniform | disagreement | close | combined
    std::string weight_metric;              // search_loss | search_shift | policy_kl | early_*
    float weight_scale = 0.0f;              // soft weight scale for disagreement metric
    float weight_power = 1.0f;              // exponent on (metric / mean)
    float weight_cap = 10.0f;               // maximum disagreement multiplier
    float close_weight = 1.0f;              // multiplier when |margin| <= close_margin
    int close_margin = 8;                   // disc threshold for "close" positions
    std::string sample_weight_mode = "sample";  // sample (CDF draw) | loss (per-sample loss multiplier)
    bool augment_symmetry = true;           // random 8-fold dihedral augmentation on the fly
    std::vector<std::string> extra_columns; // additional .games columns to validate when opening shards
};

struct SourceStats {
    std::string path;
    double ratio = 1.0;
    size_t shards = 0;
    size_t train_games = 0;
    size_t holdout_games = 0;
    size_t raw_train_candidates = 0;
    size_t kept_train_positions = 0;
    size_t kept_solve_positions = 0;
    size_t dedup_dropped = 0;
    size_t unique_canonical = 0;
    size_t holdout_positions = 0;
    // With a filter only, and of all the source's games: how many start at a position of each OpeningClass
    OpeningFilter filter = OpeningFilter::ALL;
    size_t opening_games[3] = {};
    size_t kept_games = 0;
    double classify_seconds = 0.0;
};

class DatasetLoader {
  public:
    struct Entry {
        uint32_t shard_idx = 0;   // index into source.shards, or UINT32_MAX for solve_positions
        uint32_t row_idx = 0;     // pos_idx in shard, or index into source.solve_positions
        uint64_t game_uid = 0;
        float weight = 1.0f;
    };

    explicit DatasetLoader(const LoaderConfig& cfg) : cfg_(cfg) { load(); }

    const LoaderConfig& config() const { return cfg_; }
    const std::vector<SourceStats>& source_stats() const { return stats_; }
    size_t num_sources() const { return sources_.size(); }
    size_t total_train_positions() const { return total_train_; }
    size_t total_holdout_positions() const { return holdout_.size(); }

    RowView train_row(size_t source_idx, size_t entry_idx) const {
        const SourcePool& src = sources_.at(source_idx);
        return make_view(src, src.train.at(entry_idx), uint32_t(source_idx));
    }

    size_t source_train_size(size_t source_idx) const { return sources_.at(source_idx).train.size(); }

    RowView holdout_row(size_t i) const {
        const HoldoutRef& ref = holdout_.at(i);
        return make_view(sources_.at(ref.source_idx), ref.entry, ref.source_idx);
    }

    // Draw `count` training samples according to mix ratios, sampling mode, and symmetry config.
    // Calls `fn(int slot, const RowView& row, int sym, float loss_weight)` for slot in 0..count-1.
    template <class Fn>
    void draw_batch(int count, Random& rng, Fn&& fn) const {
        if (count <= 0) return;
        if (total_train_ == 0) throw std::runtime_error("cannot draw batch: zero training positions loaded");

        // Stratified exact counts per source matching mix ratios (with randomized fractional remainder).
        std::vector<int> per_source(sources_.size(), 0);
        int assigned = 0;
        std::vector<double> frac(sources_.size(), 0.0);
        double frac_sum = 0.0;
        for (size_t s = 0; s < sources_.size(); s++) {
            const double exact = double(count) * sources_[s].ratio;
            per_source[s] = int(std::floor(exact));
            assigned += per_source[s];
            frac[s] = exact - double(per_source[s]);
            frac_sum += frac[s];
        }
        while (assigned < count) {
            double u = rng.uniform() * (frac_sum > 0.0 ? frac_sum : 1.0);
            size_t pick = sources_.size() - 1;
            double acc = 0.0;
            for (size_t s = 0; s < sources_.size(); s++) {
                acc += frac_sum > 0.0 ? frac[s] : sources_[s].ratio;
                if (u < acc) {
                    pick = s;
                    break;
                }
            }
            per_source[pick]++;
            assigned++;
        }

        // Gather (source_idx, entry_idx) pairs and shuffle within the batch.
        struct Pick {
            uint32_t source_idx;
            uint32_t entry_idx;
        };
        std::vector<Pick> picks;
        picks.reserve(size_t(count));
        for (size_t s = 0; s < sources_.size(); s++) {
            const SourcePool& src = sources_[s];
            const size_t n = src.train.size();
            const bool weighted_draw = !src.cdf.empty();
            for (int k = 0; k < per_source[s]; k++) {
                uint32_t idx = 0;
                if (weighted_draw) {
                    const double u = rng.uniform();
                    const auto it = std::upper_bound(src.cdf.begin(), src.cdf.end(), u);
                    idx = uint32_t(std::min<size_t>(size_t(it - src.cdf.begin()), n - 1));
                } else {
                    idx = uint32_t(rng.below(n));
                }
                picks.push_back({uint32_t(s), idx});
            }
        }
        for (size_t i = picks.size(); i > 1; i--) {
            const size_t j = rng.below(i);
            std::swap(picks[i - 1], picks[j]);
        }

        const bool use_loss_weight = (cfg_.sample_weight_mode == "loss");
        for (int slot = 0; slot < count; slot++) {
            const Pick& pk = picks[slot];
            const SourcePool& src = sources_[pk.source_idx];
            const Entry& e = src.train[pk.entry_idx];
            const int sym = cfg_.augment_symmetry ? int(rng.below(Othello::SYMMETRIES)) : 0;
            const float loss_w = use_loss_weight ? e.weight : 1.0f;
            fn(slot, make_view(src, e, pk.source_idx), sym, loss_w);
        }
    }

  private:
    static constexpr uint32_t SOLVE_SHARD = std::numeric_limits<uint32_t>::max();

    struct SourcePool {
        std::string path;
        double ratio = 1.0;
        std::vector<std::unique_ptr<GamesShard>> shards;
        std::vector<SolvePosition> solve_positions;
        std::vector<Entry> train;
        std::vector<double> cdf;  // non-empty when sample_weight_mode == "sample" and weights vary
    };

    struct HoldoutRef {
        uint32_t source_idx = 0;
        Entry entry;
    };

    static RowView make_view(const SourcePool& src, const Entry& e, uint32_t source_idx) {
        if (e.shard_idx == SOLVE_SHARD) {
            return RowView{nullptr, 0, &src.solve_positions[e.row_idx], source_idx, e.game_uid};
        }
        return RowView{src.shards[e.shard_idx].get(), e.row_idx, nullptr, source_idx, e.game_uid};
    }

    static std::vector<std::string> discover_shards(const std::string& path, int max_shards) {
        namespace fs = std::filesystem;
        const fs::path p(path);
        if (!fs::exists(p)) throw std::runtime_error("dataset path does not exist: " + path);
        std::vector<std::string> files;
        if (fs::is_regular_file(p)) {
            files.push_back(p.string());
        } else if (fs::is_directory(p)) {
            for (const auto& entry : fs::directory_iterator(p)) {
                if (entry.is_regular_file() && entry.path().extension() == ".games") {
                    files.push_back(entry.path().string());
                }
            }
            std::sort(files.begin(), files.end());
        } else {
            throw std::runtime_error("dataset path is neither a file nor directory: " + path);
        }
        if (files.empty()) throw std::runtime_error("no .games files found in: " + path);
        if (max_shards > 0 && int(files.size()) > max_shards) files.resize(size_t(max_shards));
        return files;
    }

    static float read_metric(const RowView& r, const std::string& name) {
        if (name == "search_loss") return r.search_loss();
        if (name == "search_shift") return r.search_shift();
        if (name == "policy_kl") return r.policy_kl();
        if (name == "early_search_loss") return r.early_search_loss();
        if (name == "early_search_shift") return r.early_search_shift();
        if (name == "early_policy_kl") return r.early_policy_kl();
        throw std::runtime_error("unknown weight_metric: " + name);
    }

    void resolve_sampling_defaults(std::string& metric, float& scale, float& close_w) const {
        if (cfg_.sample_mode != "uniform" && cfg_.sample_mode != "disagreement" && cfg_.sample_mode != "close" &&
            cfg_.sample_mode != "combined") {
            throw std::runtime_error("unknown sample_mode: " + cfg_.sample_mode +
                                     " (expected uniform|disagreement|close|combined)");
        }
        if (cfg_.sample_weight_mode != "sample" && cfg_.sample_weight_mode != "loss") {
            throw std::runtime_error("unknown sample_weight_mode: " + cfg_.sample_weight_mode +
                                     " (expected sample|loss)");
        }
        metric = cfg_.weight_metric;
        scale = cfg_.weight_scale;
        close_w = cfg_.close_weight;
        if (cfg_.sample_mode == "disagreement" || cfg_.sample_mode == "combined") {
            if (metric.empty()) metric = "search_loss";
            if (scale == 0.0f) scale = 1.0f;
        }
        if (cfg_.sample_mode == "close" || cfg_.sample_mode == "combined") {
            if (close_w == 1.0f) close_w = 2.0f;
        }
    }

    static void replay_solve_lines(const GamesShard& sh, size_t g, uint32_t source_idx, uint64_t game_uid,
                                   std::vector<SolvePosition>& out) {
        if (!sh.has_column("game_solves") || !sh.has_column("solve_line")) return;
        const uint32_t s0 = sh.solve_start(g), s1 = sh.solve_end(g);
        if (s0 == s1) return;

        const uint32_t first = sh.game_start(g), end = sh.game_end(g);
        const uint32_t game_len = end - first;
        const auto* me_col = sh.col<uint64_t>("me");
        const auto* opp_col = sh.col<uint64_t>("opp");
        const auto* player_col = sh.col<uint8_t>("player");
        const auto* action_col = sh.col<uint8_t>("action");
        const auto* solve_ply = sh.col<uint8_t>("solve_ply");
        const auto* solve_moves = sh.col<uint8_t>("solve_moves");
        const auto* solve_line = sh.col<uint8_t>("solve_line");

        for (uint32_t si = s0; si < s1; si++) {
            const uint32_t ply = solve_ply[si];
            const uint32_t len = solve_moves[si];
            if (len == 0) continue;
            const uint8_t* line = solve_line + sh.solve_line_offset(si);

            Othello::State st;
            if (ply < game_len) {
                const uint32_t p = first + ply;
                st = Othello::position(me_col[p], opp_col[p], player_col[p]);
            } else {
                const uint32_t p = end - 1;
                st = Othello::position(me_col[p], opp_col[p], player_col[p]);
                Othello::play(st, action_col[p]);
            }

            std::vector<Othello::State> states;
            states.reserve(len + 1);
            states.push_back(st);
            for (uint32_t i = 0; i < len; i++) {
                Othello::play(st, line[i]);
                states.push_back(st);
            }
            const Othello::State& final_st = states.back();

            // Skip i == 0 if ply < game_len because that exact position is already a regular row in the shard.
            const uint32_t start_i = (ply < game_len) ? 1 : 0;
            for (uint32_t i = start_i; i < len; i++) {
                const Othello::State& cur = states[i];
                if (Othello::over(cur)) break;
                SolvePosition sp;
                sp.me = cur.me;
                sp.opp = cur.opp;
                sp.legal = cur.moves;
                sp.player = cur.player;
                sp.action = line[i];
                sp.next_action = (i + 1 < len) ? line[i + 1] : NO_MOVE;
                sp.margin = int8_t(Othello::margin(final_st, cur.player));
                sp.moves_to_outcome = uint8_t(len - i);
                sp.end_me = (final_st.player == cur.player) ? final_st.me : final_st.opp;
                sp.end_opp = (final_st.player == cur.player) ? final_st.opp : final_st.me;
                sp.flags = FLAG_PERFECT | FLAG_PROVEN | FLAG_AFTER_SOLVE |
                           (sp.next_action != NO_MOVE ? FLAG_NEXT_PERFECT : 0);
                sp.game_uid = game_uid;
                sp.source_idx = source_idx;
                out.push_back(sp);
            }
        }
    }

    void load() {
        std::string eff_metric;
        float eff_scale = 0.0f, eff_close_w = 1.0f;
        resolve_sampling_defaults(eff_metric, eff_scale, eff_close_w);

        // Required core columns validated on every shard.
        std::vector<std::string> req_cols = {"me", "opp", "legal", "flags", "action", "margin", "game_moves", "visits"};
        auto add_req = [&](const std::string& col) {
            if (!col.empty() && std::find(req_cols.begin(), req_cols.end(), col) == req_cols.end()) {
                req_cols.push_back(col);
            }
        };
        if (!eff_metric.empty() && eff_scale > 0.0f) add_req(eff_metric);
        for (const std::string& col : cfg_.extra_columns) add_req(col);

        const auto specs = parse_data_specs(cfg_.data);
        sources_.reserve(specs.size());
        stats_.reserve(specs.size());
        OpeningClassifier classify;  // remembers what it has found, for all sources

        for (size_t si = 0; si < specs.size(); si++) {
            const auto shard_paths = discover_shards(specs[si].path, cfg_.max_shards);
            SourcePool pool;
            pool.path = specs[si].path;
            pool.ratio = specs[si].ratio;
            pool.shards.reserve(shard_paths.size());

            SourceStats st;
            st.path = specs[si].path;
            st.ratio = specs[si].ratio;
            st.shards = shard_paths.size();
            st.filter = specs[si].filter;

            size_t total_games_in_src = 0;
            for (const std::string& p : shard_paths) {
                auto sh = std::make_unique<GamesShard>(GamesShard::open(p, req_cols));
                sh->build_index();
                total_games_in_src += sh->num_games();
                pool.shards.push_back(std::move(sh));
            }

            std::vector<bool> kept;  // by game, if there is a filter
            if (st.filter != OpeningFilter::ALL) {
                const double from = seconds_now();
                kept.reserve(total_games_in_src);
                for (const auto& sh : pool.shards) {
                    const auto* me = sh->col<uint64_t>("me");
                    const auto* opp = sh->col<uint64_t>("opp");
                    for (size_t g = 0; g < sh->num_games(); g++) {
                        const uint32_t first = sh->game_start(g);
                        if (st.filter == OpeningFilter::NON_FLIPSIGHT) {
                            const bool is_fs = is_flipsight_opening(me[first], opp[first]);
                            st.opening_games[is_fs ? 0 : 1]++;
                            kept.push_back(!is_fs);
                        } else {
                            const OpeningClass c = classify(me[first], opp[first]);
                            st.opening_games[size_t(c)]++;
                            kept.push_back(keeps(st.filter, c));
                        }
                        st.kept_games += kept.back();
                    }
                }
                st.classify_seconds = seconds_now() - from;
            }

            // Decide game-grouped split boundaries for this source. They count the games that a filter leaves out too,
            // so two sources of one directory with different filters hold out the same games.
            const bool split_by_shards = cfg_.holdout_shards > 0;
            size_t train_shard_limit = pool.shards.size();
            size_t train_game_limit = total_games_in_src;
            if (split_by_shards) {
                if (size_t(cfg_.holdout_shards) >= pool.shards.size())
                    throw std::runtime_error("holdout_shards (" + std::to_string(cfg_.holdout_shards) +
                                             ") >= available shards (" + std::to_string(pool.shards.size()) +
                                             ") in " + pool.path);
                train_shard_limit = pool.shards.size() - size_t(cfg_.holdout_shards);
            } else if (cfg_.holdout_games > 0) {
                if (size_t(cfg_.holdout_games) >= total_games_in_src)
                    throw std::runtime_error("holdout_games (" + std::to_string(cfg_.holdout_games) +
                                             ") >= available games (" + std::to_string(total_games_in_src) +
                                             ") in " + pool.path);
                train_game_limit = total_games_in_src - size_t(cfg_.holdout_games);
            }

            std::unique_ptr<CanonicalBoardCounter> dedup;
            if (cfg_.dedup_cap > 0) dedup = std::make_unique<CanonicalBoardCounter>(4096);

            const size_t src_holdout_cap =
                cfg_.max_holdout > 0 ? std::max<size_t>(1, size_t(std::llround(double(cfg_.max_holdout) * pool.ratio)))
                                     : 0;

            size_t global_game = 0;
            for (size_t shi = 0; shi < pool.shards.size(); shi++) {
                const GamesShard& sh = *pool.shards[shi];
                const auto* me_col = sh.col<uint64_t>("me");
                const auto* opp_col = sh.col<uint64_t>("opp");
                const auto* flg_col = sh.col<uint8_t>("flags");
                const size_t ng = sh.num_games();

                for (size_t g = 0; g < ng; g++, global_game++) {
                    if (!kept.empty() && !kept[global_game]) continue;
                    const bool is_holdout = split_by_shards ? (shi >= train_shard_limit) : (global_game >= train_game_limit);
                    const uint64_t game_uid = (uint64_t(si) << 48) | uint64_t(global_game);
                    if (is_holdout) st.holdout_games++;
                    else st.train_games++;

                    const uint32_t p0 = sh.game_start(g), p1 = sh.game_end(g);
                    for (uint32_t p = p0; p < p1; p++) {
                        if (!cfg_.all_positions && !(flg_col[p] & FLAG_FULL)) continue;
                        if (is_holdout) {
                            if (src_holdout_cap == 0 || st.holdout_positions < src_holdout_cap) {
                                holdout_.push_back({uint32_t(si), Entry{uint32_t(shi), p, game_uid, 1.0f}});
                                st.holdout_positions++;
                            }
                        } else {
                            st.raw_train_candidates++;
                            if (dedup) {
                                const uint32_t cnt = dedup->increment(canonical_board(me_col[p], opp_col[p]));
                                if (int(cnt) > cfg_.dedup_cap) {
                                    st.dedup_dropped++;
                                    continue;
                                }
                            }
                            pool.train.push_back(Entry{uint32_t(shi), p, game_uid, 1.0f});
                        }
                    }

                    if (cfg_.include_solve_lines) {
                        const size_t before_sz = pool.solve_positions.size();
                        replay_solve_lines(sh, g, uint32_t(si), game_uid, pool.solve_positions);
                        for (size_t k = before_sz; k < pool.solve_positions.size(); k++) {
                            const SolvePosition& sp = pool.solve_positions[k];
                            if (is_holdout) {
                                if (src_holdout_cap == 0 || st.holdout_positions < src_holdout_cap) {
                                    holdout_.push_back(
                                        {uint32_t(si), Entry{SOLVE_SHARD, uint32_t(k), game_uid, 1.0f}});
                                    st.holdout_positions++;
                                }
                            } else {
                                st.raw_train_candidates++;
                                if (dedup) {
                                    const uint32_t cnt = dedup->increment(canonical_board(sp.me, sp.opp));
                                    if (int(cnt) > cfg_.dedup_cap) {
                                        st.dedup_dropped++;
                                        continue;
                                    }
                                }
                                pool.train.push_back(Entry{SOLVE_SHARD, uint32_t(k), game_uid, 1.0f});
                                st.kept_solve_positions++;
                            }
                        }
                    }
                }
            }

            if (pool.train.empty())
                throw std::runtime_error("zero training positions kept from source: " + pool.path +
                                         (kept.empty() ? "" : std::string(" with the opening filter ") +
                                                                  OPENING_FILTERS[size_t(st.filter)]));

            st.kept_train_positions = pool.train.size();
            st.unique_canonical = dedup ? dedup->unique_count() : 0;

            // Compute sampling / loss weights for this source.
            const bool use_disagreement = !eff_metric.empty() && eff_scale > 0.0f;
            const bool use_close = (eff_close_w != 1.0f);
            if (use_disagreement || use_close) {
                std::vector<double> mvals;
                double inv_mean = 1.0;
                if (use_disagreement) {
                    mvals.resize(pool.train.size());
                    double sum_m = 0.0;
                    for (size_t i = 0; i < pool.train.size(); i++) {
                        const float v = read_metric(make_view(pool, pool.train[i], uint32_t(si)), eff_metric);
                        const double dv = std::isfinite(v) ? std::max(0.0, double(v)) : 0.0;
                        mvals[i] = dv;
                        sum_m += dv;
                    }
                    const double mean_m = sum_m / double(pool.train.size());
                    inv_mean = mean_m > 1e-9 ? (1.0 / mean_m) : 1.0;
                }

                double total_w = 0.0;
                std::vector<double> weights(pool.train.size(), 1.0);
                for (size_t i = 0; i < pool.train.size(); i++) {
                    double w = 1.0;
                    if (use_disagreement) {
                        const double term =
                            1.0 + double(eff_scale) * std::pow(mvals[i] * inv_mean, double(cfg_.weight_power));
                        w *= std::min(double(cfg_.weight_cap), term);
                    }
                    if (use_close) {
                        const RowView rv = make_view(pool, pool.train[i], uint32_t(si));
                        if (std::abs(int(rv.margin())) <= cfg_.close_margin) w *= double(eff_close_w);
                    }
                    weights[i] = w;
                    total_w += w;
                }
                const double mean_w = total_w / double(pool.train.size());
                for (size_t i = 0; i < pool.train.size(); i++) {
                    pool.train[i].weight = float(weights[i] / mean_w);
                }
                if (cfg_.sample_weight_mode == "sample") {
                    pool.cdf.resize(pool.train.size());
                    double acc = 0.0;
                    for (size_t i = 0; i < pool.train.size(); i++) {
                        acc += weights[i];
                        pool.cdf[i] = acc / total_w;
                    }
                    pool.cdf.back() = 1.0;
                }
            }

            total_train_ += pool.train.size();
            sources_.push_back(std::move(pool));
            stats_.push_back(std::move(st));
        }
    }

    LoaderConfig cfg_;
    std::vector<SourcePool> sources_;
    std::vector<SourceStats> stats_;
    std::vector<HoldoutRef> holdout_;
    size_t total_train_ = 0;
};

}  // namespace othello::distill

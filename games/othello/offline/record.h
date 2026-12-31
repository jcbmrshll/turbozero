// Binary dataset format for offline self-play generation and fine-tuning experiments.
// Each dataset stores every move of every game contiguously so trajectories can be replayed
// and any value-target mixing (single-step Q, TD(lambda), k-step, clamping) or sampling rule
// (32-visit snapshot vs 128-visit disagreement, outcome surprise, soft weights) can be tested
// without regenerating data.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../game.h"

namespace othello::offline {

constexpr char MAGIC[8] = {'T', 'Z', 'O', 'F', 'F', '0', '1', '\0'};
constexpr uint32_t VERSION = 1;

constexpr uint8_t FLAG_FULL = 1 << 0;         // searched at full_visits
constexpr uint8_t FLAG_NOISY = 1 << 1;        // had Dirichlet noise at root
constexpr uint8_t FLAG_PROVEN = 1 << 2;       // root proven during search
constexpr uint8_t FLAG_AFTER_SOLVE = 1 << 3;  // move at or after the first endgame solve point

struct MoveRecord {
    Othello::Input input;            // 16 bytes
    float policy[Othello::ACTIONS];  // 260 bytes: visit shares of final search
    uint8_t legal[9];                // 9 bytes
    uint8_t flags;                   // 1 byte: FLAG_*
    uint8_t action;                  // 1 byte: move actually played
    uint8_t ply;                     // 1 byte: 0, 1, ...
    uint8_t moves_to_outcome;        // 1 byte: moves to solve point or end (clamped 255)
    uint8_t player;                  // 1 byte: 0 or 1
    int8_t outcome_margin;           // 1 byte: exact solved/final disc margin [-64, 64]
    uint8_t raw_top_action;          // 1 byte: network's highest-prior legal move
    uint32_t game_id;                // 4 bytes
    float search_value;              // 4 bytes: final search root Q
    float raw_value;                 // 4 bytes: network's own margin at root
    float search_loss;               // 4 bytes: Q(best) - Q(raw_top) at final visits
    float search_shift;              // 4 bytes: |search_value - raw_value| at final visits
    float policy_kl;                 // 4 bytes: KL(pi_final || prior)
    float fast_value;                // 4 bytes: root Q at snapshot_visits (or == search_value)
    float fast_loss;                 // 4 bytes: loss at snapshot_visits
    float fast_shift;                // 4 bytes: shift at snapshot_visits
    float fast_kl;                   // 4 bytes: KL(pi_fast || prior) at snapshot_visits
    uint8_t fast_top_action;         // 1 byte: most visited at snapshot_visits
    uint8_t search_top_action;       // 1 byte: most visited at final visits
    uint8_t _pad[2];                 // 2 bytes

    bool is_legal(int a) const { return (legal[a / 8] >> (a % 8)) & 1; }
};
static_assert(sizeof(MoveRecord) == 336);
static_assert(std::is_trivially_copyable_v<MoveRecord>);

struct DatasetHeader {
    char magic[8];
    uint32_t version;
    uint32_t record_bytes;
    uint64_t games;
    uint64_t moves;
    int32_t full_visits;
    int32_t fast_visits;
    int32_t snapshot_visits;
    int32_t seed;
    float full_share;
    float noisy_share;
    float full_noise;
    float fast_noise;
    float prior_temperature;
    float value_scale;
    int32_t solve_empties;
    int32_t stop_low;
    int32_t stop_high;
    int32_t leaf_empties;
    float solve_later;
    uint8_t reserved[164];
};
static_assert(sizeof(DatasetHeader) == 256);
static_assert(std::is_trivially_copyable_v<DatasetHeader>);

struct Dataset {
    DatasetHeader header{};
    std::vector<MoveRecord> moves;
};

inline Dataset read_dataset(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open dataset: " + path);
    Dataset ds;
    in.read(reinterpret_cast<char*>(&ds.header), sizeof(DatasetHeader));
    if (!in || memcmp(ds.header.magic, MAGIC, sizeof(MAGIC)) != 0 || ds.header.version != VERSION ||
        ds.header.record_bytes != sizeof(MoveRecord))
        throw std::runtime_error("invalid dataset header: " + path);
    ds.moves.resize(ds.header.moves);
    in.read(reinterpret_cast<char*>(ds.moves.data()), std::streamsize(ds.header.moves * sizeof(MoveRecord)));
    if (!in) throw std::runtime_error("truncated dataset: " + path);
    return ds;
}

// Compute game spans [start, end) for every contiguous game in `moves`.
struct GameSpan {
    size_t start, end;
    uint32_t game_id;
};

inline std::vector<GameSpan> game_spans(const std::vector<MoveRecord>& moves) {
    std::vector<GameSpan> spans;
    for (size_t i = 0; i < moves.size();) {
        const uint32_t gid = moves[i].game_id;
        size_t j = i + 1;
        while (j < moves.size() && moves[j].game_id == gid) j++;
        spans.push_back({i, j, gid});
        i = j;
    }
    return spans;
}

// Value target computation for a single move at index `idx` within game span [start, end).
// `q_mode`:
//   "self"          -> rec.search_value
//   "td:<lam>"      -> TD(lambda) over all subsequent moves' search_value up to solve point (1-step ahead, excludes Q_t)
//   "td_full:<lam>" -> TD(lambda) over subsequent FULL moves' search_value up to solve point
//   "kstep:<k>"     -> search_value k moves ahead (or exact outcome if solve_ply <= idx + k)
//   "clamp:<delta>" -> outcome_margin clamped to [search_value - delta, search_value + delta]
//   "raw"           -> rec.raw_value
inline float compute_alt_value(const std::vector<MoveRecord>& moves, size_t start, size_t end, size_t idx,
                               const std::string& q_mode) {
    const MoveRecord& rec = moves[idx];
    const float z = float(rec.outcome_margin);
    if (q_mode == "self" || q_mode.empty()) return rec.search_value;
    if (q_mode == "raw") return rec.raw_value;
    if (q_mode.starts_with("clamp:")) {
        const float delta = std::stof(q_mode.substr(6));
        return std::clamp(z, rec.search_value - delta, rec.search_value + delta);
    }
    const size_t solve_idx = std::min(end, idx + size_t(rec.moves_to_outcome));
    if (q_mode.starts_with("kstep:")) {
        const size_t k = size_t(std::stoi(q_mode.substr(6)));
        if (k == 0) return rec.search_value;
        if (idx + k >= solve_idx || idx + k >= end) return z;
        const MoveRecord& fut = moves[idx + k];
        const float sign = fut.player == rec.player ? 1.f : -1.f;
        return sign * fut.search_value;
    }
    if (q_mode.starts_with("td:") || q_mode.starts_with("td_full:")) {
        const bool full_only = q_mode.starts_with("td_full:");
        const float lam = std::stof(q_mode.substr(full_only ? 8 : 3));
        if (rec.moves_to_outcome <= 1) return z;
        double acc = 0.0, rem = 1.0;
        for (size_t j = idx + 1; j < solve_idx && j < end; j++) {
            if (full_only && !(moves[j].flags & FLAG_FULL)) continue;
            const float sign = moves[j].player == rec.player ? 1.f : -1.f;
            acc += rem * (1.0 - lam) * double(sign * moves[j].search_value);
            rem *= lam;
        }
        acc += rem * double(z);
        return float(std::clamp(acc, -64.0, 64.0));
    }
    throw std::runtime_error("unknown q_mode: " + q_mode);
}

// Compute mixing share in [0, 1] for a move.
// `share_mode`:
//   "const:<alpha>"
//   "ramp:<most>:<none_to>:<most_from>"
//   "even:<most>:<none_to>:<most_from>:<max_abs_q>"  (fades linearly to 0 between max_abs_q/2 and max_abs_q)
inline float compute_share(const MoveRecord& rec, const std::string& share_mode) {
    if (share_mode.empty() || share_mode == "none") return 0.f;
    if (share_mode.starts_with("const:")) return std::clamp(std::stof(share_mode.substr(6)), 0.f, 1.f);
    auto parse_floats = [](const std::string& s) {
        std::vector<float> out;
        size_t pos = 0;
        while (pos < s.size()) {
            size_t next = s.find(':', pos);
            out.push_back(std::stof(s.substr(pos, next == std::string::npos ? next : next - pos)));
            if (next == std::string::npos) break;
            pos = next + 1;
        }
        return out;
    };
    if (share_mode.starts_with("ramp:")) {
        const auto v = parse_floats(share_mode.substr(5));
        if (v.size() != 3) throw std::runtime_error("ramp expects ramp:most:none_to:most_from");
        const float most = v[0], none_to = v[1], most_from = v[2];
        const float m = float(rec.moves_to_outcome);
        if (m <= none_to) return 0.f;
        if (m >= most_from) return most;
        return most * (m - none_to) / (most_from - none_to);
    }
    if (share_mode.starts_with("even:")) {
        const auto v = parse_floats(share_mode.substr(5));
        if (v.size() != 4) throw std::runtime_error("even expects even:most:none_to:most_from:max_abs_q");
        const float most = v[0], none_to = v[1], most_from = v[2], max_q = v[3];
        const float m = float(rec.moves_to_outcome);
        float s = m <= none_to ? 0.f : m >= most_from ? most : most * (m - none_to) / (most_from - none_to);
        const float aq = std::fabs(rec.search_value);
        if (aq >= max_q) return 0.f;
        if (aq > max_q * 0.5f) s *= (max_q - aq) / (max_q * 0.5f);
        return s;
    }
    throw std::runtime_error("unknown share_mode: " + share_mode);
}

// Compute a scalar priority/disagreement score for a move (for Q3 selection or soft weighting).
inline float selection_score(const MoveRecord& r, const std::string& metric) {
    if (metric == "fast_shift") return r.fast_shift;
    if (metric == "fast_loss") return r.fast_loss;
    if (metric == "fast_kl") return r.fast_kl;
    if (metric == "search_shift") return r.search_shift;
    if (metric == "search_loss") return r.search_loss;
    if (metric == "search_kl") return r.policy_kl;
    if (metric == "outcome_err") return std::fabs(float(r.outcome_margin) - r.raw_value);
    if (metric == "search_outcome_err") return std::fabs(float(r.outcome_margin) - r.search_value);
    if (metric == "fast_top_change") return float(r.fast_top_action != r.raw_top_action);
    if (metric == "search_top_change") return float(r.search_top_action != r.raw_top_action);
    if (metric == "policy_entropy") {
        float ent = 0.f;
        for (float p : r.policy)
            if (p > 0.f) ent -= p * std::log(p);
        return ent;
    }
    throw std::runtime_error("unknown selection metric: " + metric);
}

}  // namespace othello::offline

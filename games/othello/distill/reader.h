// Fast memory-mapped reader for Othello `.games` dataset shards (games/othello/dataset.h format).
//
// Reads the text header (settings + column descriptors) and maps the 64-byte-aligned binary columns
// without copying data. Unused columns are never paged in by the OS.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../dataset.h"
#include "../game.h"

namespace othello::distill {

constexpr uint8_t FLAG_FULL = 1;
constexpr uint8_t FLAG_NOISY = 2;
constexpr uint8_t FLAG_PROVEN = 4;
constexpr uint8_t FLAG_AFTER_SOLVE = 8;
constexpr uint8_t FLAG_PERFECT = 16;
constexpr uint8_t FLAG_NEXT_PERFECT = 32;
constexpr uint8_t PASS_ACTION = 64;
constexpr uint8_t NO_MOVE = 255;

// Exact IEEE-754 binary16 -> float32 conversion (pure C++, safe on host in all build precisions).
inline float fp16_to_float(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
        if (mant != 0) bits |= 0x00400000u;  // canonical quiet NaN
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline size_t dtype_bytes(const std::string& type) {
    if (type == "u1" || type == "i1") return 1;
    if (type == "u2" || type == "f2") return 2;
    if (type == "f4") return 4;
    if (type == "u8") return 8;
    throw std::runtime_error("unknown .games column type: " + type);
}

template <class T>
constexpr bool matches_dtype(const std::string& type) {
    if constexpr (std::is_same_v<T, uint8_t>) return type == "u1";
    else if constexpr (std::is_same_v<T, int8_t>) return type == "i1";
    else if constexpr (std::is_same_v<T, uint16_t>) return type == "u2" || type == "f2";
    else if constexpr (std::is_same_v<T, float>) return type == "f4";
    else if constexpr (std::is_same_v<T, uint64_t>) return type == "u8";
    else return false;
}

inline int legal_move_count(uint64_t legal_mask) {
    return legal_mask ? __builtin_popcountll(legal_mask) : 1;
}

inline void legal_mask_to_bytes(uint64_t legal_mask, uint8_t legal_bytes[9]) {
    std::memcpy(legal_bytes, &legal_mask, 8);
    legal_bytes[8] = legal_mask == 0 ? 1 : 0;
}

// Reconstruct a dense [65] float array from a sparse u2 move column (visits, early_visits).
inline void unpack_dense_u16(uint64_t legal_mask, const uint16_t* sparse, float out[Othello::ACTIONS],
                             float fill = 0.0f) {
    std::fill_n(out, Othello::ACTIONS, fill);
    if (legal_mask == 0) {
        out[Othello::PASS] = float(sparse[0]);
        return;
    }
    uint64_t m = legal_mask;
    int k = 0;
    while (m) {
        const int sq = __builtin_ctzll(m);
        m &= m - 1;
        out[sq] = float(sparse[k++]);
    }
}

// Reconstruct a dense [65] float array from a sparse f2 move column (logit, q, early_q, noisy_prior).
inline void unpack_dense_f2(uint64_t legal_mask, const uint16_t* sparse, float out[Othello::ACTIONS],
                            float fill = 0.0f) {
    std::fill_n(out, Othello::ACTIONS, fill);
    if (legal_mask == 0) {
        out[Othello::PASS] = fp16_to_float(sparse[0]);
        return;
    }
    uint64_t m = legal_mask;
    int k = 0;
    while (m) {
        const int sq = __builtin_ctzll(m);
        m &= m - 1;
        out[sq] = fp16_to_float(sparse[k++]);
    }
}

// Unpack sparse u2 visits into a normalized probability distribution over legal moves (or pass).
// Returns the total visit count. If total == 0, leaves `out` zeroed.
inline uint32_t unpack_visit_policy(uint64_t legal_mask, const uint16_t* sparse_visits, float out[Othello::ACTIONS]) {
    std::fill_n(out, Othello::ACTIONS, 0.0f);
    if (legal_mask == 0) {
        const uint32_t v = sparse_visits[0];
        if (v > 0) out[Othello::PASS] = 1.0f;
        return v;
    }
    uint64_t m = legal_mask;
    uint32_t total = 0;
    int k = 0;
    while (m) {
        const int sq = __builtin_ctzll(m);
        m &= m - 1;
        const uint16_t v = sparse_visits[k++];
        out[sq] = float(v);
        total += v;
    }
    if (total > 0) {
        const float inv = 1.0f / float(total);
        m = legal_mask;
        while (m) {
            const int sq = __builtin_ctzll(m);
            m &= m - 1;
            out[sq] *= inv;
        }
    }
    return total;
}

struct ColumnDesc {
    std::string name;
    std::string type;
    size_t count = 0;
    size_t width = 1;
    size_t offset = 0;      // byte offset from start of file (64-byte aligned)
    size_t byte_size = 0;
};

// Memory-mapped `.games` shard. Non-copyable, movable.
class GamesShard {
  public:
    GamesShard() = default;
    GamesShard(const GamesShard&) = delete;
    GamesShard& operator=(const GamesShard&) = delete;
    GamesShard(GamesShard&& other) noexcept { move_from(std::move(other)); }
    GamesShard& operator=(GamesShard&& other) noexcept {
        if (this != &other) {
            close_map();
            move_from(std::move(other));
        }
        return *this;
    }
    ~GamesShard() { close_map(); }

    // Open and validate header. If `requested_columns` is non-empty, verifies those columns exist.
    // Unused columns remain unmapped in physical memory until accessed.
    static GamesShard open(const std::string& path, const std::vector<std::string>& requested_columns = {}) {
        GamesShard s;
        s.path_ = path;
        s.fd_ = ::open(path.c_str(), O_RDONLY);
        if (s.fd_ < 0) throw std::runtime_error("cannot open .games shard: " + path);
        struct stat st{};
        if (::fstat(s.fd_, &st) != 0) {
            s.close_map();
            throw std::runtime_error("cannot stat .games shard: " + path);
        }
        s.file_size_ = size_t(st.st_size);
        if (s.file_size_ == 0) {
            s.close_map();
            throw std::runtime_error("empty .games shard: " + path);
        }
        void* p = ::mmap(nullptr, s.file_size_, PROT_READ, MAP_PRIVATE, s.fd_, 0);
        if (p == MAP_FAILED) {
            s.close_map();
            throw std::runtime_error("mmap failed for .games shard: " + path);
        }
        s.data_ = static_cast<const uint8_t*>(p);
        s.parse_header();
        for (const std::string& req : requested_columns) {
            if (!s.has_column(req))
                throw std::runtime_error(path + ": missing requested column \"" + req + "\"");
        }
        s.parse_shard_number();
        return s;
    }

    const std::string& path() const { return path_; }
    size_t file_size() const { return file_size_; }
    uint64_t shard_number() const { return shard_number_; }
    const std::map<std::string, std::string>& settings() const { return settings_; }
    const std::map<std::string, ColumnDesc>& columns() const { return columns_; }
    bool has_column(const std::string& name) const { return columns_.count(name) > 0; }

    const ColumnDesc& desc(const std::string& name) const {
        const auto it = columns_.find(name);
        if (it == columns_.end()) throw std::runtime_error(path_ + ": unknown column \"" + name + "\"");
        return it->second;
    }

    size_t rows(const std::string& name) const { return desc(name).count; }

    template <class T>
    const T* col(const std::string& name) const {
        const ColumnDesc& d = desc(name);
        if (!matches_dtype<T>(d.type))
            throw std::runtime_error(path_ + ": column \"" + name + "\" has type " + d.type +
                                     ", incompatible with requested C++ type");
        return reinterpret_cast<const T*>(data_ + d.offset);
    }

    // Read a scalar float from an f2 column at index `i`.
    float f2_at(const std::string& name, size_t i) const { return fp16_to_float(col<uint16_t>(name)[i]); }

    // Build per-position and per-game offset indices (reads only game_moves, legal, flags, game_solves, solve_moves).
    void build_index() const {
        if (indexed_) return;
        const size_t n_games = rows("game_moves");
        const size_t n_pos = rows("me");
        const auto* gm = col<uint8_t>("game_moves");
        const auto* leg = col<uint64_t>("legal");
        const auto* flg = col<uint8_t>("flags");

        game_first_.resize(n_games + 1);
        pos_game_.resize(n_pos);
        uint32_t acc = 0;
        for (size_t g = 0; g < n_games; g++) {
            game_first_[g] = acc;
            const uint32_t end = acc + gm[g];
            if (end > n_pos) throw std::runtime_error(path_ + ": game_moves sum exceeds position count");
            for (uint32_t p = acc; p < end; p++) pos_game_[p] = uint32_t(g);
            acc = end;
        }
        game_first_[n_games] = acc;
        if (acc != n_pos) throw std::runtime_error(path_ + ": game_moves sum != position count");

        move_at_.resize(n_pos + 1);
        deep_idx_.resize(n_pos);
        deep_move_at_.clear();
        uint32_t m_acc = 0, dm_acc = 0;
        int32_t d_count = 0;
        for (size_t p = 0; p < n_pos; p++) {
            move_at_[p] = m_acc;
            const uint32_t c = uint32_t(legal_move_count(leg[p]));
            m_acc += c;
            if (flg[p] & FLAG_FULL) {
                deep_idx_[p] = d_count++;
                deep_move_at_.push_back(dm_acc);
                dm_acc += c;
            } else {
                deep_idx_[p] = -1;
            }
        }
        move_at_[n_pos] = m_acc;
        deep_move_at_.push_back(dm_acc);
        num_deep_ = size_t(d_count);

        if (has_column("visits") && rows("visits") != size_t(m_acc))
            throw std::runtime_error(path_ + ": visits row count does not match legal move sum");
        if (has_column("early_search_value") && rows("early_search_value") != num_deep_)
            throw std::runtime_error(path_ + ": early_search_value row count does not match FULL flag count");
        if (has_column("early_visits") && rows("early_visits") != size_t(dm_acc))
            throw std::runtime_error(path_ + ": early_visits row count does not match deep legal move sum");

        if (has_column("game_solves") && has_column("solve_moves")) {
            const auto* gs = col<uint8_t>("game_solves");
            const size_t n_solves = rows("solve_moves");
            const auto* sm = col<uint8_t>("solve_moves");
            solve_first_.resize(n_games + 1);
            uint32_t s_acc = 0;
            for (size_t g = 0; g < n_games; g++) {
                solve_first_[g] = s_acc;
                s_acc += gs[g];
            }
            solve_first_[n_games] = s_acc;
            if (s_acc != n_solves) throw std::runtime_error(path_ + ": game_solves sum != solve count");

            solve_line_at_.resize(n_solves + 1);
            uint32_t l_acc = 0;
            for (size_t s = 0; s < n_solves; s++) {
                solve_line_at_[s] = l_acc;
                l_acc += sm[s];
            }
            solve_line_at_[n_solves] = l_acc;
            if (has_column("solve_line") && rows("solve_line") != size_t(l_acc))
                throw std::runtime_error(path_ + ": solve_moves sum != solve_line count");
        }
        indexed_ = true;
    }

    size_t num_games() const { return rows("game_moves"); }
    size_t num_positions() const { return rows("me"); }
    size_t num_deep() const {
        build_index();
        return num_deep_;
    }

    uint32_t game_start(size_t g) const {
        build_index();
        return game_first_[g];
    }
    uint32_t game_end(size_t g) const {
        build_index();
        return game_first_[g + 1];
    }
    uint32_t pos_game(size_t p) const {
        build_index();
        return pos_game_[p];
    }
    uint32_t move_offset(size_t p) const {
        build_index();
        return move_at_[p];
    }
    int32_t deep_index(size_t p) const {
        build_index();
        return deep_idx_[p];
    }
    uint32_t deep_move_offset(size_t deep_i) const {
        build_index();
        return deep_move_at_[deep_i];
    }
    uint32_t solve_start(size_t g) const {
        build_index();
        return solve_first_.empty() ? 0 : solve_first_[g];
    }
    uint32_t solve_end(size_t g) const {
        build_index();
        return solve_first_.empty() ? 0 : solve_first_[g + 1];
    }
    uint32_t solve_line_offset(size_t s) const {
        build_index();
        return solve_line_at_.empty() ? 0 : solve_line_at_[s];
    }

    // Global game id within this dataset directory (matches dataset.py's Games.game_ids).
    uint64_t game_id(size_t local_game) const {
        const auto it = settings_.find("file_games");
        const uint64_t fg = it != settings_.end() ? std::stoull(it->second) : uint64_t(num_games());
        return shard_number_ * fg + uint64_t(local_game);
    }

    // Dense legal-move helpers for position `p`.
    void dense_visits(size_t p, float out[Othello::ACTIONS]) const {
        build_index();
        unpack_dense_u16(col<uint64_t>("legal")[p], col<uint16_t>("visits") + move_at_[p], out, 0.0f);
    }
    uint32_t dense_visit_policy(size_t p, float out[Othello::ACTIONS]) const {
        build_index();
        return unpack_visit_policy(col<uint64_t>("legal")[p], col<uint16_t>("visits") + move_at_[p], out);
    }
    void dense_logit(size_t p, float out[Othello::ACTIONS], float fill = 0.0f) const {
        build_index();
        unpack_dense_f2(col<uint64_t>("legal")[p], col<uint16_t>("logit") + move_at_[p], out, fill);
    }
    void dense_q(size_t p, float out[Othello::ACTIONS], float fill = NAN) const {
        build_index();
        unpack_dense_f2(col<uint64_t>("legal")[p], col<uint16_t>("q") + move_at_[p], out, fill);
    }
    void dense_early_visits(size_t p, float out[Othello::ACTIONS]) const {
        build_index();
        const int32_t d = deep_idx_[p];
        if (d < 0) {
            std::fill_n(out, Othello::ACTIONS, 0.0f);
            return;
        }
        unpack_dense_u16(col<uint64_t>("legal")[p], col<uint16_t>("early_visits") + deep_move_at_[d], out, 0.0f);
    }
    void dense_early_q(size_t p, float out[Othello::ACTIONS], float fill = NAN) const {
        build_index();
        const int32_t d = deep_idx_[p];
        if (d < 0) {
            std::fill_n(out, Othello::ACTIONS, fill);
            return;
        }
        unpack_dense_f2(col<uint64_t>("legal")[p], col<uint16_t>("early_q") + deep_move_at_[d], out, fill);
    }
    void dense_noisy_prior(size_t p, float out[Othello::ACTIONS], float fill = 0.0f) const {
        build_index();
        const int32_t d = deep_idx_[p];
        if (d < 0) {
            std::fill_n(out, Othello::ACTIONS, fill);
            return;
        }
        unpack_dense_f2(col<uint64_t>("legal")[p], col<uint16_t>("noisy_prior") + deep_move_at_[d], out, fill);
    }
    void margin_logits(size_t p, float out[65]) const {
        build_index();
        const int32_t d = deep_idx_[p];
        if (d < 0) {
            std::fill_n(out, 65, 0.0f);
            return;
        }
        const uint16_t* row = col<uint16_t>("margin_logits") + size_t(d) * 65;
        for (int i = 0; i < 65; i++) out[i] = fp16_to_float(row[i]);
    }

  private:
    void close_map() {
        if (data_) {
            ::munmap(const_cast<uint8_t*>(data_), file_size_);
            data_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
    }

    void move_from(GamesShard&& o) noexcept {
        path_ = std::move(o.path_);
        fd_ = o.fd_;
        o.fd_ = -1;
        data_ = o.data_;
        o.data_ = nullptr;
        file_size_ = o.file_size_;
        o.file_size_ = 0;
        shard_number_ = o.shard_number_;
        settings_ = std::move(o.settings_);
        columns_ = std::move(o.columns_);
        indexed_ = o.indexed_;
        num_deep_ = o.num_deep_;
        game_first_ = std::move(o.game_first_);
        pos_game_ = std::move(o.pos_game_);
        move_at_ = std::move(o.move_at_);
        deep_idx_ = std::move(o.deep_idx_);
        deep_move_at_ = std::move(o.deep_move_at_);
        solve_first_ = std::move(o.solve_first_);
        solve_line_at_ = std::move(o.solve_line_at_);
    }

    void parse_header() {
        size_t pos = 0;
        auto read_line = [&](std::string& line) -> bool {
            if (pos >= file_size_) return false;
            const void* nl = std::memchr(data_ + pos, '\n', file_size_ - pos);
            if (!nl) return false;
            const size_t end = static_cast<const uint8_t*>(nl) - data_;
            line.assign(reinterpret_cast<const char*>(data_ + pos), end - pos);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            pos = end + 1;
            return true;
        };

        std::string line;
        // 1. Settings block
        while (read_line(line) && !line.empty()) {
            const size_t sp = line.find(' ');
            if (sp == std::string::npos)
                throw std::runtime_error(path_ + ": malformed setting line: " + line);
            settings_[line.substr(0, sp)] = line.substr(sp + 1);
        }
        // 2. Columns block
        std::vector<ColumnDesc> ordered;
        while (read_line(line) && !line.empty()) {
            ColumnDesc d;
            std::istringstream iss(line);
            if (!(iss >> d.name >> d.type >> d.count >> d.width))
                throw std::runtime_error(path_ + ": malformed column line: " + line);
            d.byte_size = d.count * d.width * dtype_bytes(d.type);
            ordered.push_back(std::move(d));
        }
        if (ordered.empty()) throw std::runtime_error(path_ + ": header has no columns");

        size_t at = othello::padded(pos);
        for (ColumnDesc& d : ordered) {
            d.offset = at;
            if (at + d.byte_size > file_size_)
                throw std::runtime_error(path_ + ": file truncated in column " + d.name);
            at += othello::padded(d.byte_size);
            columns_[d.name] = d;
        }
        if (at != file_size_)
            throw std::runtime_error(path_ + ": file size mismatch (" + std::to_string(file_size_) + " vs expected " +
                                     std::to_string(at) + ")");
    }

    void parse_shard_number() {
        const std::string stem = std::filesystem::path(path_).stem().string();
        try {
            size_t idx = 0;
            const uint64_t val = std::stoull(stem, &idx);
            if (idx == stem.size()) {
                shard_number_ = val;
                return;
            }
        } catch (...) {
        }
        shard_number_ = 0;
    }

    std::string path_;
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t file_size_ = 0;
    uint64_t shard_number_ = 0;
    std::map<std::string, std::string> settings_;
    std::map<std::string, ColumnDesc> columns_;

    mutable bool indexed_ = false;
    mutable size_t num_deep_ = 0;
    mutable std::vector<uint32_t> game_first_;
    mutable std::vector<uint32_t> pos_game_;
    mutable std::vector<uint32_t> move_at_;
    mutable std::vector<int32_t> deep_idx_;
    mutable std::vector<uint32_t> deep_move_at_;
    mutable std::vector<uint32_t> solve_first_;
    mutable std::vector<uint32_t> solve_line_at_;
};

}  // namespace othello::distill

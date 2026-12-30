// What a learner and the actors that play for it pass each other, on one machine or many: two kinds of
// file in the run's directory. core/README.md, "Playing on other machines", says how to use it, and has a
// program in Python that writes positions.
//
//     play/network                     from the learner, after each epoch: the averaged weights and all settings
//     play/positions/<actor>/000012    from an actor: new positions. Its files count up from 1, and are used
//                                      in that order: the next ones wait a minute for one that is missing
//
// Each is written aside, in the same directory and with the ending .part, then renamed. It is
//
//     "<bytes> <crc>\n"     the size of all that follows and its CRC-32 (zlib's), as decimal numbers
//     "<name> <value>\n"    lines of text, in any order
//     "\n"                  an empty line, then the data. Numbers are little-endian
//
// The network's lines are the settings (settings.cuh), `epoch`, after which it was published, -1 for the
// first weights of all, and `finished`, 1 once the run is over. Its data is a .weights file (files.h).
// It isn't always newer than the last: a learner that lost some epochs goes on from an earlier one.
//
// A file of positions has the lines
//
//     layout       how a position lies in the data, "input 0 16, policy 16 260, ...": each field's name,
//                  first byte and bytes, and at last the size of a whole one. It must be the one the
//                  learner's program has, which the error for another says
//     epoch        that of the network the actor had when it wrote the file
//     positions    how many there are, may be 0: an actor writes a file every 10 s at least, which
//                  tells the learner that it is alive
//     seconds      since its last file
//
// and any of self-play's metrics since then, by the names they have in metrics.jsonl: positions_evaluated,
// moves_played and games_finished, and game_length and games_drawn, which are averages over those games.
// An actor with a GPU can also say how it used its machine since its last file, for the watch in gpu_idle.h:
// gpu_busy_seconds, cpu_seconds, leaf_wait_seconds, solve_wait_seconds, solve_cpu_seconds and outside_seconds.
// And how things are now: cpus, games_unsolved, which wait for their outcomes, and max_gpu_idle, its own limit.
// The data is the positions, each a Sample<G> (game.h), and then an int32 for each: the epoch of the
// weights that searched it. A Sample has
//
//     input     what the network sees, as the game defines it, for the player to move
//     policy    float32 for each move: the search's share of visits, 0 for illegal moves, 1 in all
//     legal     a bit for each move, the first in the lowest bit of the first byte
//     picked    a byte: 0 if it was searched in full by chance (game.h)
//     result    float32: 1, 0 or -1 for the player to move, once the game has ended
//     search_value    float32: what the search thought the position was worth to that player, in the
//               search's units (game.h). NaN if the actor doesn't know
//     labels    float32 each: the game's own, as the game defines them
#pragma once
#include <cstddef>
#include <optional>

#include "files.h"
#include "game.h"
#include "network.h"

inline uint32_t crc32(const char* data, size_t size) {
    static const std::vector<uint32_t> table = [] {
        std::vector<uint32_t> t(256);
        for (uint32_t i = 0; i < 256; i++) {
            t[i] = i;
            for (int bit = 0; bit < 8; bit++) t[i] = t[i] >> 1 ^ (t[i] & 1 ? 0xedb88320 : 0);
        }
        return t;
    }();
    uint32_t crc = ~0u;
    for (size_t i = 0; i < size; i++) crc = crc >> 8 ^ table[(crc ^ uint8_t(data[i])) & 0xff];
    return ~crc;
}

struct Parcel {
    std::map<std::string, std::string> lines;
    std::string data;

    double number(const std::string& name) const {
        double value = NAN;
        const auto line = lines.find(name);
        if (line != lines.end())
            std::from_chars(line->second.data(), line->second.data() + line->second.size(), value);
        if (!std::isfinite(value)) throw std::runtime_error("it has no number for \"" + name + "\"");
        return value;
    }
    void write(const std::string& path) const {
        std::string rest;
        for (const auto& [name, value] : lines) rest += name + " " + value + "\n";
        rest += "\n" + data;
        replace_file(path, std::to_string(rest.size()) + " " + std::to_string(crc32(rest.data(), rest.size())) + "\n" + rest);
    }
    // none if there is no whole one: its bytes may still be on their way
    static std::optional<Parcel> read(const std::string& path) {
        const std::string file = read_file(path);
        size_t size = 0, at = file.find('\n');
        unsigned crc = 0;
        if (at++ == std::string::npos || sscanf(file.c_str(), "%zu %u", &size, &crc) != 2 || file.size() - at != size ||
            crc32(&file[at], size) != crc)
            return {};
        Parcel parcel;
        while (at < file.size() && file[at] != '\n') {
            const size_t end = std::min(file.find('\n', at), file.size()), space = std::min(file.find(' ', at), end);
            parcel.lines[file.substr(at, space - at)] = file.substr(std::min(space + 1, end), end - std::min(space + 1, end));
            at = end + 1;
        }
        parcel.data = file.substr(std::min(at + 1, file.size()));
        return parcel;
    }
};

// A network's weights as one array, with their statistics after them, from and to the tensors of a file
inline std::vector<Tensor> to_tensors(const std::vector<real_t>& all, const std::vector<Param>& in_files) {
    std::vector<Tensor> tensors;
    for (const Param& p : in_files)
        tensors.push_back({p.name, p.shape, {all.begin() + p.offset, all.begin() + p.offset + p.size()}});
    return tensors;
}
inline std::vector<real_t> from_tensors(const std::vector<Tensor>& tensors, const std::string& path,
                                        const std::vector<Param>& in_files) {
    std::vector<Tensor> wanted;
    size_t size = 0;
    for (const Param& p : in_files) wanted.push_back({p.name, p.shape, {}}), size = std::max(size, size_t(p.offset + p.size()));
    take_weights(tensors, path, wanted);
    std::vector<real_t> all(size);
    for (size_t i = 0; i < wanted.size(); i++)
        std::copy(wanted[i].values.begin(), wanted[i].values.end(), all.begin() + in_files[i].offset);
    return all;
}

// Adds more of self-play's metrics: up, or for those that are averages over games, by the games. Those that
// say how things are take the last value
inline void add(Metrics& to, const Metrics& more) {
    const auto found = more.find("games_finished");
    const double games = to["games_finished"], others = found == more.end() ? 0 : found->second;
    for (const auto& [name, value] : more)
        if (name == "games_unsolved" || name == "cpus" || name == "max_gpu_idle") to[name] = value;
        else if (name != "game_length" && name != "games_drawn" && name != "outcomes_changed") to[name] += value;
        else if (others > 0) to[name] = (to[name] * games + value * others) / (games + others);
}

template <GameLike G>
struct Positions {
    std::vector<Sample<G>> samples;
    std::vector<int32_t> epochs;  // of the weights that searched each

    void add(const std::vector<Sample<G>>& more, const std::vector<int>& their_epochs) {
        samples.insert(samples.end(), more.begin(), more.end());
        epochs.insert(epochs.end(), their_epochs.begin(), their_epochs.end());
    }

    // drops those searched by weights from before `epoch`. Returns how many
    size_t drop_before(int epoch) {
        const size_t all = samples.size();
        size_t kept = 0;
        for (size_t i = 0; i < all; i++)
            if (epochs[i] >= epoch) samples[kept] = samples[i], epochs[kept++] = epochs[i];
        samples.resize(kept), epochs.resize(kept);
        return all - kept;
    }

    static std::string layout() {
        using S = Sample<G>;
        std::string text;
        auto field = [&](const char* name, size_t from, size_t bytes) {
            text += std::string(name) + " " + std::to_string(from) + " " + std::to_string(bytes) + ", ";
        };
        field("input", offsetof(S, input), sizeof(S::input)), field("policy", offsetof(S, policy), sizeof(S::policy));
        field("legal", offsetof(S, legal), sizeof(S::legal));
        field("moves_to_outcome", offsetof(S, moves_to_outcome), 1), field("picked", offsetof(S, picked), 1);
        field("result", offsetof(S, result), sizeof(S::result));
        field("search_value", offsetof(S, search_value), sizeof(S::search_value));
        field("labels", offsetof(S, labels), sizeof(S::labels));
        return text + "size " + std::to_string(sizeof(S));
    }

    // the first `count` of them, which it then forgets
    void write(const std::string& path, size_t count, int epoch, double seconds, const Metrics& metrics) {
        Parcel file;
        for (const auto& [name, value] : metrics) file.lines[name] = shortest(value);
        file.lines["layout"] = layout(), file.lines["epoch"] = std::to_string(epoch);
        file.lines["positions"] = std::to_string(count), file.lines["seconds"] = shortest(seconds);
        file.data.assign(reinterpret_cast<const char*>(samples.data()), count * sizeof(samples[0]));
        file.data.append(reinterpret_cast<const char*>(epochs.data()), count * sizeof(epochs[0]));
        file.write(path);
        samples.erase(samples.begin(), samples.begin() + count), epochs.erase(epochs.begin(), epochs.begin() + count);
    }
    // throws, saying what is wrong, if this program can't have written such a file
    explicit Positions(const Parcel& file) {
        const auto theirs = file.lines.find("layout");
        if (theirs == file.lines.end() || theirs->second != layout())
            throw std::runtime_error("its positions are laid out as \"" +
                                     (theirs == file.lines.end() ? "" : theirs->second) + "\", and here as \"" + layout() + "\"");
        const size_t count = file.data.size() / (sizeof(Sample<G>) + sizeof(int32_t));
        if (file.number("positions") != count || file.data.size() % (sizeof(Sample<G>) + sizeof(int32_t)))
            throw std::runtime_error("it has " + std::to_string(file.data.size()) + " bytes for " +
                                     file.lines.at("positions") + " positions");
        samples.resize(count), epochs.resize(count);
        memcpy(samples.data(), file.data.data(), count * sizeof(samples[0]));
        memcpy(epochs.data(), file.data.data() + count * sizeof(samples[0]), count * sizeof(epochs[0]));
        for (size_t i = 0; i < count; i++)
            if (const std::string why = wrong_with(samples[i]); !why.empty())
                throw std::runtime_error("position " + std::to_string(i) + " has " + why);
    }
    Positions() = default;

  private:
    static std::string wrong_with(const Sample<G>& s) {
        float sum = 0;
        for (int a = 0; a < G::ACTIONS; a++) {
            if (!(s.policy[a] >= 0)) return "a policy of " + shortest(s.policy[a]) + " for move " + std::to_string(a);
            if (s.policy[a] > 0 && !s.is_legal(a)) return "a policy for move " + std::to_string(a) + ", which isn't legal";
            sum += s.policy[a];
        }
        if (!(fabs(sum - 1) < 1e-3f)) return "a policy that sums to " + shortest(sum);
        if (!(fabs(s.result) <= 1)) return "a result of " + shortest(s.result);
        if (std::isinf(s.search_value)) return "a search_value of " + shortest(s.search_value);
        for (float label : s.labels)
            if (!std::isfinite(label)) return "a label that isn't finite";
        if constexpr (requires { G::possible(s); })
            if (!G::possible(s)) return "an input, legal moves, result or labels that the game can't have";
        return "";
    }
};

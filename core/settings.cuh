// Every setting of a run, once: its name, its range, and whether it may change while the run goes
// on. The command line (--learning-rate 0.001), `live` (learning_rate 0.001), config.json and the
// saved state are all read or written by this list. A head's weight in the loss is <head>_weight.
#pragma once
#include <algorithm>

#include "files.h"
#include "selfplay.cuh"
#include "trainer.cuh"

struct RunSettings {
    int epochs = 200;
    int positions = 65536;  // new ones an epoch, at least
    float passes = 8;       // how often each is trained on, on average
    int buffer = 2'000'000;
    float learning_rate = 1e-3f;
    float average_epochs = 4;     // the averaged weights look back over about as many
    int statistics_batches = 32;  // that the averaged weights' statistics are taken over
    int save_every = 10;          // epochs
    int keep_every = 0;           // epochs, whose saves all stay, in states/ (files.h). 0: none does
    int seed = 0;
    int distributed = 0;  // 1: other machines may play for this one (core/README.md)
    float max_gpu_idle = 0.1f;  // of the time: with more in three epochs in a row, on any machine, the run ends
    // The directory of a run to go on from, in a new one, by its settings, or one of its states/. Or a
    // .weights file: a new run from those weights, at epoch 0, with no positions and no Adam moments
    std::string from;
    TrainerSettings trainer;      // head weights: 1 each, unless the game's program gives others
    SelfPlaySettings selfplay;
    std::vector<Size> sizes;      // the network's own

    void place_sizes() const {  // for the networks made from now on
        for (const Size& size : sizes) *size.at = size.value;
    }
};

// The lines of such a text, "name value", by the name: more than one for a setting that comes again
inline std::map<std::string, std::string> lines_by_name(const std::string& text) {
    std::map<std::string, std::string> all;
    std::istringstream lines(text);
    for (std::string line, name; std::getline(lines, line);)
        if (std::istringstream(line) >> name) all[name] += line + "\n";
    return all;
}
inline std::string last_value(const std::string& lines) {
    std::string name, value, last;
    for (std::istringstream all(lines); all >> name && std::getline(all >> std::ws, value);) last = value;
    return last;
}
// Those of `text` for the settings that have other lines in `before`, or none
inline std::string new_lines(const std::string& text, const std::string& before) {
    std::string some;
    auto old = lines_by_name(before);
    for (const auto& [name, lines] : lines_by_name(text))
        if (lines != old[name]) some += lines;
    return some;
}

template <GameLike G, class H, class C = ByTemperature, class E = NoEndgame>
struct Settings : RunSettings {
    explicit Settings(const RunSettings& defaults, const C& choice = {}, const E& endgame = {})
        : RunSettings(defaults), choice(choice), endgame(endgame) {
        trainer.head_weights.resize(H::COUNT, 1);
    }

    Starts<G> starts;  // of self-play's games
    C choice;          // of its moves
    E endgame;         // where it finds outcomes before the end

    std::vector<Setting> list() {
        constexpr bool LIVE = true;
        constexpr double MANY = 1e9;
        std::vector<Setting> all = {
            {"epochs", &epochs, 0, MANY, LIVE},
            {"positions", &positions, 1, MANY},
            {"passes", &passes, 0.001, 1000, LIVE},
            {"buffer", &buffer, 1, MANY},
            {"batch", &trainer.batch, 1, MANY},
            {"learning_rate", &learning_rate, 0, 1, LIVE},
            {"weight_decay", &trainer.weight_decay, 0, 100, LIVE},
            {"head_weight_decay", &trainer.head_weight_decay, 0, 100, LIVE},
            {"momentum", &trainer.momentum, 0, 0.9999},
            {"search_share", &trainer.search_share.most, 0, 1, LIVE},
            {"search_share_none_to", &trainer.search_share.none_to, 0, 255, LIVE},
            {"search_share_most_from", &trainer.search_share.most_from, 1, 256, LIVE},
            {"average_epochs", &average_epochs, 1, 1000, LIVE},
            {"statistics_batches", &statistics_batches, 1, MANY},
            {"save_every", &save_every, 1, MANY},
            {"keep_every", &keep_every, 0, MANY, LIVE},
            {"seed", &seed, 0, MANY},
            {"distributed", &distributed, 0, 1},
            {"max_gpu_idle", &max_gpu_idle, 0, 1, LIVE},
            {"from", &from},
            {"games", &selfplay.games, 1, MANY},
            {"play_batch", &selfplay.play_batch, 1, MANY},
            {"full_share", &selfplay.full_share, 0.001, 1, LIVE},
            {"pick_loss", &selfplay.pick_loss, 0, MANY, LIVE},
            {"pick_shift", &selfplay.pick_shift, 0, MANY, LIVE},
        };
        for (Size& size : sizes) all.push_back({size.name, &size.value, 1, MANY});
        for (const Setting& s : starts.list()) all.push_back(s);
        for (const Setting& s : choice.list()) all.push_back(s);
        for (const Setting& s : endgame.list()) all.push_back(s);
        for (auto [kind, search] : {std::pair{"full_", &selfplay.full}, {"fast_", &selfplay.fast}}) {
            const std::string k = kind;
            all.push_back({k + "visits", &search->visits, 1, MANY, LIVE});
            all.push_back({k + "noise", &search->noise, 0, 1, LIVE});
            all.push_back({k + "noise_alpha", &search->noise_alpha, 0.001, 1000, LIVE});
            all.push_back({k + "prior_temperature", &search->prior_temperature, 0.001, 1000, LIVE});
            all.push_back({k + "value_scale", &search->value_scale, 0, MANY, LIVE});
        }
        for (int h = 0; h < H::COUNT; h++)
            all.push_back({std::string(H::NAMES[h]) + "_weight", &trainer.head_weights[h], 0, 1e6, LIVE});
        return all;
    }

    void set(const std::string& name, const std::string& value) {
        for (const Setting& s : list())
            if (s.name == name) return s.set(value);
        throw std::runtime_error("no setting is named " + name);
    }

    // "name value" a line
    std::string text() {
        std::string text;
        for (const Setting& s : list()) text += s.name + " " + s.text() + "\n";
        return text;
    }
    // the settings with the changes in such a text, which may be those of a running run only. Lines that name
    // no setting go to `unknown`, if it is given
    Settings changed(const std::string& text, bool running, std::string* unknown = nullptr) const {
        Settings next = *this;
        std::istringstream lines(text);
        for (std::string line; std::getline(lines, line);) {
            std::string name, value;
            std::istringstream words(line);
            if (!(words >> name)) continue;
            std::getline(words >> std::ws, value);
            value.erase(value.find_last_not_of(" \t\r") + 1);
            const std::vector<Setting> all = next.list();
            const auto s = std::find_if(all.begin(), all.end(), [&](const Setting& s) { return s.name == name; });
            if (running && (s == all.end() || !s->live)) {
                std::string can;
                for (const Setting& s : all)
                    if (s.live) can += " " + s.name;
                throw std::runtime_error(name + " can't change while the run goes on. These can:" + can);
            }
            if (unknown && s == all.end()) *unknown += line + "\n";
            else next.set(name, value);
        }
        next.check();
        return next;
    }
    // name to value, as JSON; of those that differ from `before`, if given
    std::map<std::string, std::string> json(Settings* before = nullptr) {
        std::map<std::string, std::string> fields;
        const std::vector<Setting> all = list(), old = before ? before->list() : all;
        for (size_t i = 0; i < all.size(); i++) {
            if (before && all[i].text() == old[i].text()) continue;
            fields[all[i].name] = std::holds_alternative<std::string*>(all[i].value) ? in_quotes(all[i].text()) : all[i].text();
        }
        return fields;
    }

  private:
    template <class... Head>
    static bool own_units(Heads<Head...> heads) {
        const bool each[] = {HasOutcome<Head>...};
        return each[value_head(heads)];
    }
    // what no single range says
    void check() const {
        if (positions < trainer.batch)
            throw std::runtime_error("positions must be at least batch: the first epoch trains on them");
        if (buffer < trainer.batch) throw std::runtime_error("buffer must be at least batch");
        if (positions * double(passes) < trainer.batch) throw std::runtime_error("passes is too low for a step an epoch");
        if (trainer.search_share.most > 0 && !learns_search<G>(H{}))
            throw std::runtime_error("search_share is over 0, and no head here learns from the search's value");
        if (trainer.search_share.most_from <= trainer.search_share.none_to)
            throw std::runtime_error("search_share_most_from must be over search_share_none_to");
        if (own_units(H{}) && !(selfplay.full.value_scale > 0 && selfplay.fast.value_scale > 0))
            throw std::runtime_error("full_value_scale and fast_value_scale must be over 0: the values the search uses, "
                                     "the " + std::string(H::NAMES[value_head(H{})]) + " head's, are not from -1 to 1");
    }
};

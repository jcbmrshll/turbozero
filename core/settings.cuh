// Every setting of a run, once: its name, its range, and whether it may change while the run goes
// on. The command line (--learning-rate 0.001), `live` (learning_rate 0.001), config.json and the
// saved state are all read or written by this list. A head's weight in the loss is <head>_weight.
#pragma once
#include <algorithm>
#include <iomanip>
#include <variant>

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
    int seed = 0;
    std::string from;             // the directory of a run to go on from, in a new one
    TrainerSettings trainer;      // head weights: 1 each, unless the game's program gives others
    SelfPlaySettings selfplay;
};

struct Setting {
    std::string name;
    std::variant<int*, float*, std::string*> value;
    double least = 0, most = 0;
    bool live = false;

    std::string text() const {
        return std::visit([](auto* v) {
            if constexpr (std::is_same_v<decltype(v), std::string*>) return *v;
            else return shortest(*v);
        }, value);
    }
    void set(const std::string& text) const {
        std::visit([&](auto* v) {
            if constexpr (std::is_same_v<decltype(v), std::string*>) {
                *v = text;
            } else {
                auto number = *v;
                const char* end = text.data() + text.size();
                const auto [stop, error] = std::from_chars(text.data(), end, number);
                if (error != std::errc() || stop != end || !(number >= least && number <= most))
                    throw std::runtime_error(name + " can't be \"" + text + "\": it is a" +
                                             (std::is_same_v<decltype(number), int> ? " whole" : "") + " number from " +
                                             shortest(least) + " to " + shortest(most));
                *v = number;
            }
        }, value);
    }
};

template <class H>
struct Settings : RunSettings {
    explicit Settings(const RunSettings& defaults) : RunSettings(defaults) { trainer.head_weights.resize(H::COUNT, 1); }

    std::vector<Setting> list() {
        constexpr bool LIVE = true;
        constexpr double MANY = 1e9;
        std::vector<Setting> all = {
            {"epochs", &epochs, 0, MANY, LIVE},
            {"positions", &positions, 1, MANY},
            {"passes", &passes, 0.001, 1000},
            {"buffer", &buffer, 1, MANY},
            {"batch", &trainer.batch, 1, MANY},
            {"learning_rate", &learning_rate, 0, 1, LIVE},
            {"weight_decay", &trainer.weight_decay, 0, 100, LIVE},
            {"momentum", &trainer.momentum, 0, 0.9999},
            {"average_epochs", &average_epochs, 1, 1000},
            {"statistics_batches", &statistics_batches, 1, MANY},
            {"save_every", &save_every, 1, MANY},
            {"seed", &seed, 0, MANY},
            {"from", &from},
            {"games", &selfplay.games, 1, MANY},
            {"full_share", &selfplay.full_share, 0.001, 1, LIVE},
            {"temperature_start", &selfplay.temperature_start, 0, 100, LIVE},
            {"temperature_end", &selfplay.temperature_end, 0, 100, LIVE},
            {"temperature_halflife", &selfplay.temperature_halflife, 0.001, MANY, LIVE},
        };
        for (auto [kind, search] : {std::pair{"full_", &selfplay.full}, {"fast_", &selfplay.fast}}) {
            const std::string k = kind;
            all.push_back({k + "visits", &search->visits, 1, MANY, LIVE});
            all.push_back({k + "noise", &search->noise, 0, 1, LIVE});
            all.push_back({k + "noise_alpha", &search->noise_alpha, 0.001, 1000, LIVE});
            all.push_back({k + "prior_temperature", &search->prior_temperature, 0.001, 1000, LIVE});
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
    // the settings with the changes in such a text, which may be those of a running run only
    Settings changed(const std::string& text, bool running) const {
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
            next.set(name, value);
        }
        return next;
    }
    // name to value, as JSON; of those that differ from `before`, if given
    std::map<std::string, std::string> json(Settings* before = nullptr) {
        std::map<std::string, std::string> fields;
        const std::vector<Setting> all = list(), old = before ? before->list() : all;
        for (size_t i = 0; i < all.size(); i++) {
            if (before && all[i].text() == old[i].text()) continue;
            std::ostringstream quoted;
            quoted << std::quoted(all[i].text());
            fields[all[i].name] = std::holds_alternative<std::string*>(all[i].value) ? quoted.str() : all[i].text();
        }
        return fields;
    }
    // what no single range says
    void check() const {
        if (positions < trainer.batch)
            throw std::runtime_error("positions must be at least batch: the first epoch trains on them");
        if (buffer < trainer.batch) throw std::runtime_error("buffer must be at least batch");
        if (positions * double(passes) < trainer.batch) throw std::runtime_error("passes is too low for a step an epoch");
    }
};

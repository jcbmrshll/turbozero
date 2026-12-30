// Positions of Nim from random play, in place of self-play. The policy to learn is the move that
// wins, if one does.
#pragma once
#include <unistd.h>

#include "../../files.h"
#include "../../selfplay.cuh"
#include "toy.cuh"

class RandomPlay {
  public:
    RandomPlay(const SelfPlaySettings& settings, const Starts<Nim>&, int, uint64_t seed) : settings(settings), random{seed} {}

    SelfPlaySettings settings;
    Starts<Nim> starts;
    ByTemperature choice;
    NoEndgame endgame;
    Metrics metrics;
    void set_network(const real_t*, Statistics) {}
    std::vector<Sample<Nim>> play(int positions) {
        std::vector<Sample<Nim>> samples;
        const Random before = random;
        random.state += searched++;
        metrics = {{"games_finished", 0}};
        while (int(samples.size()) < positions) {
            std::vector<Nim::State> game{Nim::start(random)};
            while (!Nim::over(game.back())) {
                Nim::State s = game.back();
                int a = random.below(Nim::ACTIONS);
                while (!Nim::legal(s, a)) a = random.below(Nim::ACTIONS);
                Nim::play(s, a);
                game.push_back(s);
            }
            for (size_t i = 0; i + 1 < game.size(); i++) {
                Sample<Nim> s{};
                s.input = Nim::input(game[i]);
                int best = -1;
                for (int a = 0; a < Nim::ACTIONS; a++) {
                    if (!Nim::legal(game[i], a)) continue;
                    s.legal[a / 8] |= 1 << a % 8;
                    Nim::State next = game[i];
                    Nim::play(next, a);
                    if (best < 0 || !Nim::wins(next)) best = a;
                }
                s.policy[best] = 1;
                s.result = Nim::result(game.back(), Nim::player(game[i]));
                Nim::labels(game[i], game.back(), s.labels);
                samples.push_back(s);
            }
            metrics["games_finished"]++;
        }
        if (stop_asked) return random = before, searched--, std::vector<Sample<Nim>>();
        return samples;
    }
    // For runs on several machines: a few games at a time, or none, until it is told to pause
    static inline bool idle = false;
    int epoch = 0;
    int64_t made = 0;
    std::vector<int> epochs;
    template <class Pause>
    std::vector<Sample<Nim>> go_on(const Pause& pause) {
        std::vector<Sample<Nim>> samples;
        double games = 0;
        for (made = 0; !pause(); made = samples.size()) {
            if (idle) usleep(200);
            else {
                const std::vector<Sample<Nim>> more = play(1);
                samples.insert(samples.end(), more.begin(), more.end()), games += metrics["games_finished"];
            }
        }
        metrics = {{"games_finished", games}};
        epochs.assign(samples.size(), epoch);
        return samples;
    }
    void keep(StateFile& file) { file("random play", &random, 1), searched = file.saving ? searched : 0; }
    bool keep_trees(StateFile& file) {
        Random of = random;
        file("the moment", &of, 1);
        if (of.state != random.state) return false;
        file("calls", &searched, 1);
        return true;
    }

  private:
    Random random;
    int searched = 0;  // in the place of search trees: calls of play() so far, which change the games to come
};

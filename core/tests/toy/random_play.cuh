// Positions of Nim from random play, in place of self-play. The policy to learn is the move that
// wins, if one does.
#pragma once
#include "../../files.h"
#include "../../selfplay.cuh"
#include "toy.cuh"

class RandomPlay {
  public:
    RandomPlay(const SelfPlaySettings& settings, int, uint64_t seed) : settings(settings), random{seed} {}

    SelfPlaySettings settings;
    ByTemperature choice;
    NoEndgame endgame;
    Metrics metrics;
    void set_network(const real_t*, Statistics) {}
    std::vector<Sample<Nim>> play(int positions) {
        std::vector<Sample<Nim>> samples;
        const Random before = random;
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
        if (stop_asked) return random = before, std::vector<Sample<Nim>>();
        return samples;
    }
    void keep(StateFile& file) { file("random play", &random, 1); }

  private:
    Random random;
};

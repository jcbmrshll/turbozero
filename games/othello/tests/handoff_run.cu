// A training program for the CPU, with a network that computes nothing: tests/test_handoff_state.py starts it from
// states that handoff_state.py made, as the real programs need a GPU. All but the network and self-play is theirs.
#include "../../../core/run.cuh"
#include "../endgame.h"

struct Idle {  // its tensors are named and shaped as those of a variant of the 12x128 are
    static constexpr int STATISTICS = 5;
    static std::vector<Param> params() {
        std::vector<Param> all{{"stem.w", 0, {3, 10, 3, 3}, 1}, {"pass.b", 270, {1}, 1}, {"patterns.edge8.table", 271, {2, 4, 3}, 1}};
        all.push_back({"stem.a", 295, {3}, 0, 1, Decay::NONE, false, 0}), all.push_back({"b0.rays.pooled.a", 298, {2}, 0, 1, Decay::NONE, false, 3});
        all.push_back({"stem.b", 300, {3}, 0, 0, Decay::NONE}), all.push_back({"b0.rays.pooled.b", 303, {2}, 0, 0, Decay::NONE});
        return all;
    }
    Idle(int, Mode) {}
    void forward(Mode, const real_t*, Statistics, const Othello::Input*, int count, real_t* const* outputs) {
        for (int h = 0; outputs && h < 2; h++) std::fill_n(outputs[h], count * (h ? 1 : Othello::ACTIONS), real_t(0));
    }
    void backward(const real_t*, const Othello::Input*, int, const real_t* const*, real_t* grads) { std::fill_n(grads, 305, real_t(0)); }
};

struct Play {
    Play(const SelfPlaySettings& settings, const Starts<Othello>&, int, uint64_t seed) : settings(settings), random{seed} {}
    SelfPlaySettings settings;
    Starts<Othello> starts;
    ByTemperature choice;
    OthelloEndgame endgame;
    Metrics metrics;
    int epoch = 0;
    int64_t made = 0;
    std::vector<int> epochs;

    void set_network(const real_t*, Statistics) {}
    std::vector<Sample<Othello>> play(int positions) {
        std::vector<Sample<Othello>> samples(positions);
        for (Sample<Othello>& s : samples) {
            const Othello::State at = Othello::start(random);
            s.input = Othello::input(at), s.policy[std::countr_zero(at.moves)] = 1;
            memcpy(s.legal, &at.moves, 8);
        }
        metrics = {{"games_finished", positions}};
        return samples;
    }
    template <class Pause>
    std::vector<Sample<Othello>> go_on(const Pause&) { return {}; }
    void keep(StateFile& file) { file("play", &random, 1); }
    bool keep_trees(StateFile&) { return true; }

  private:
    Random random;
};

int main(int argc, char** argv) {
    return run<Othello, Idle, Heads<Policy<Othello>, Value<Othello>>, ByTemperature, OthelloEndgame, Play, void>(argc, argv);
}

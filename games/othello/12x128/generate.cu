// Makes a dataset with the 12x128 network: ./build.sh othello/12x128/generate.cu. ../generate.cuh says how
#include "../generate.cuh"
#include "12x128.cuh"

int main(int argc, char** argv) {
    // As run #1780 played at its end (core/README.md, "From a run of the JAX code")
    othello::GenerateSettings settings;
    settings.full = {.visits = 1024, .noise = 0.25f, .noise_alpha = 0.3f, .prior_temperature = 1.5f, .value_scale = 6};
    settings.fast = {.visits = 256, .prior_temperature = 1.5f, .value_scale = 6};
    settings.choice = {.start = 0.5f, .end = 0.05f, .halflife = 8};
    return othello::generate<GameNetwork, GameHeads>(argc, argv, settings);
}

// precision: float64 bf16
// The large network's kernels, in a small one: at full size this takes seconds
#include "../../../core/checks.cuh"
#include "../12x128/12x128.cuh"
int main() { return check_game<Game, RayNetwork<othello::Rays<3, 32, false, true>>, GameHeads>("othello_12x128"); }

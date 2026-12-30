// precision: float64 bf16 cpu
#include "../../../core/checks.cuh"
#include "../othello.cuh"
int main() { return check_game<Game, GameNetwork, GameHeads>("othello"); }

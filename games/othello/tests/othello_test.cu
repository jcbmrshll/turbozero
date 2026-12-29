// precision: float64 bf16
#include "../../../core/checks.cuh"
#include "../othello.cuh"
int main() { return check_game<Game, GameNetwork, GameHeads>("othello"); }

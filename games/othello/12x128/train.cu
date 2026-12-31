// Trains the 12x128 network on Othello: ./build.sh othello/12x128, then build/12x128 --dir runs/a
#include "12x128.cuh"
#include "program.cuh"

int main(int argc, char** argv) { return train_margin<GameNetwork>(argc, argv); }

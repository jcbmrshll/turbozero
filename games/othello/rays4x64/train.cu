// Trains a 4x64 with all the parts of the 12x128, for experiments that a night on one GPU should settle:
// ./build.sh othello/rays4x64, then build/rays4x64 --dir runs/a
#include "../12x128/program.cuh"

int main(int argc, char** argv) { return train_margin<RayNetwork<othello::Rays<4, 64, true, true>>>(argc, argv); }

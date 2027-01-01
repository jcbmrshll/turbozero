// Has two networks play each other, of any two kinds, and says by how much one is stronger:
//
//     ./build.sh othello/duel.cu
//     build/duel --weights-a runs/a/weights/000180.weights --weights-b ft2k.weights --pairs 1000 --visits 1024
//
// A moves first in one game of each pair and B in the other. `--visits-a 1024 --visits-b 1130` gives B more visits, so
// that both take the same time: the result says how long a move took each.
//
// It knows the networks below. Each takes its time to compile, so for others, or for two alone:
//
//     . ./toolchain.sh
//     compile games/othello/duel.cu build/duel bf16 -O3 -DDUEL_ALL_ARCHS=1
//     compile games/othello/duel.cu build/duel bf16 -O3 -DDUEL_ARCH_A=GameNetwork -DDUEL_ARCH_B=othello::variants::Net16x128
#include "12x128/arch_list.cuh"
#include "duel.cuh"

#if defined(DUEL_ARCH_A) || defined(DUEL_ARCH_B)
#if !defined(DUEL_ARCH_A) || !defined(DUEL_ARCH_B)
#error "DUEL_ARCH_A and DUEL_ARCH_B go together"
#endif
#define DUEL_ARCHS(X) X("a", DUEL_ARCH_A) X("b", DUEL_ARCH_B)
#elif defined(DUEL_ALL_ARCHS) && DUEL_ALL_ARCHS
#define DUEL_ARCHS(X) OTHELLO_ALL_ARCHS(X)
#elif defined(DUEL_BAKEOFF) && DUEL_BAKEOFF
#define DUEL_ARCHS(X)                                                 \
    X("12x128", GameNetwork)                                          \
    X("12x128_full_stem", othello::variants::Net12x128FullStem)       \
    X("13x128_exp15_full", othello::variants::Net13x128Exp15Full)     \
    X("12x128_10r2a_full", othello::variants::Net12x128_10r2aFull)
#elif defined(DUEL_BAKEOFF2) && DUEL_BAKEOFF2
#define DUEL_ARCHS(X)                                                 \
    X("12x128", GameNetwork)                                          \
    X("12x128_10r2a_plus", othello::variants::Net12x128_10r2aPlus)    \
    X("13x128_exp15_plus", othello::variants::Net13x128Exp15Plus)     \
    X("12x128_full_stem", othello::variants::Net12x128FullStem)
#else
#define DUEL_ARCHS(X)                                                 \
    X("12x128", GameNetwork)                                          \
    X("12x128_extra_planes", othello::variants::Net12x128ExtraPlanes) \
    X("12x128_exp15", othello::variants::Net12x128Exp15)              \
    X("13x128_exp15_plus", othello::variants::Net13x128Exp15Plus)     \
    X("14x128_exp15_plus", othello::variants::Net14x128Exp15Plus)
#endif

int main(int argc, char** argv) {
#define DUEL_ARCH(NAME, TYPE) othello::duel::arch<TYPE, GameHeads>(NAME),
    return othello::duel::run({argv + 1, argv + argc}, {DUEL_ARCHS(DUEL_ARCH)});
#undef DUEL_ARCH
}

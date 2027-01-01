// Every network there is a name for: the 12x128, and the variants of arch_variants.cuh.
#pragma once
#include "12x128.cuh"
#include "arch_variants.cuh"

#define OTHELLO_ALL_ARCHS(X)                                           \
    X("12x128", GameNetwork)                                           \
    X("baseline12x128", othello::variants::Baseline12x128)             \
    X("16x96", othello::variants::Net16x96)                            \
    X("8x160", othello::variants::Net8x160)                            \
    X("16x128", othello::variants::Net16x128)                          \
    X("12x192", othello::variants::Net12x192)                          \
    X("12x128_exp15", othello::variants::Net12x128Exp15)               \
    X("13x128_exp15", othello::variants::Net13x128Exp15)               \
    X("14x128_exp15", othello::variants::Net14x128Exp15)               \
    X("13x128_exp15_plus", othello::variants::Net13x128Exp15Plus)      \
    X("14x128_exp15_plus", othello::variants::Net14x128Exp15Plus)      \
    X("13x128_exp15_full", othello::variants::Net13x128Exp15Full)      \
    X("12x128_gated15", othello::variants::Net12x128Gated15)           \
    X("12x128_gated20", othello::variants::Net12x128Gated20)           \
    X("12x128_rich_head", othello::variants::Net12x128RichHead)        \
    X("12x128_nopat", othello::variants::Net12x128NoPat)               \
    X("12x128_pat4", othello::variants::Net12x128Pat4)                 \
    X("12x128_phase2", othello::variants::Net12x128Phase2)             \
    X("12x128_phase4", othello::variants::Net12x128Phase4)             \
    X("12x128_ext_pat", othello::variants::Net12x128ExtPat)            \
    X("12x128_pat14", othello::variants::Net12x128Pat14)               \
    X("12x128_extra_planes", othello::variants::Net12x128ExtraPlanes)  \
    X("12x128_full_stem", othello::variants::Net12x128FullStem)        \
    X("12x128_10r2a", othello::variants::Net12x128_10r2a)              \
    X("12x128_10r2a_plus", othello::variants::Net12x128_10r2aPlus)     \
    X("12x128_10r2a_full", othello::variants::Net12x128_10r2aFull)     \
    X("12x128_8r4a", othello::variants::Net12x128_8r4a)                \
    X("12x128_6r6a", othello::variants::Net12x128_6r6a)                \
    X("12x128_12a", othello::variants::Net12x128_12a)

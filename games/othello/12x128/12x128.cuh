// Othello with the network of the large runs, as a program's (core/README.md, "A game's folder").
#pragma once
#include "margin.cuh"

using GameNetwork = RayNetwork<othello::Rays<12, 128, true, true>>;  // with pattern tables, and attention and phases
static_assert(NetworkLike<GameNetwork, Othello>);

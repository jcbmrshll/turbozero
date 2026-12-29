// Othello as a program's (core/README.md, "A game's folder").
#pragma once
#include "../../core/heads.cuh"
#include "network.cuh"

using Game = Othello;
using GameNetwork = OthelloNetwork;
using GameHeads = Heads<Policy<Othello>, Value<Othello>>;

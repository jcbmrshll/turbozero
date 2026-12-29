// Connect Four as a program's (core/README.md, "A game's folder").
#pragma once
#include "../../core/heads.cuh"
#include "network.cuh"

using Game = ConnectFour;
using GameNetwork = ResidualNetwork<4, 64>;
using GameHeads = Heads<Policy<ConnectFour>, Value<ConnectFour>>;

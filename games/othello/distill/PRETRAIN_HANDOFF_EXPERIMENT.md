# Starting self-play from a distilled network: experiment design

Status: a design. Nothing here has been run except where a number is called measured. It was written on 2026-12-31 from the code at `e4006144`.

**Question.** Can a network trained offline on deep `.games` data (fixed shards of 1,024-visit searches) go on improving in self-play, instead of losing strength as every hand-off did in November 2026? And if so, does a better architecture then beat what we have?

**Answer so far, and the plan.**

- The best single explanation of November is not the buffer, the optimizer's moments or BatchNorm: each was tested then and made no difference. It is that an *annealed* network, trained on noise-free labels, was put back on a *hot constant learning rate* with noisy labels. It is a hypothesis; Stage 0 tests it for $0.
- One of the brief's premises is wrong today: a network distilled from scratch is not stronger than its teacher. At 10,000 steps its own 1,024-visit search is as good as #1792's at 256, so its self-play labels would be worse than the corpus it came from.
- No C++ is needed for the main arm. A Python tool of about 100 lines that writes a hand-off state is enough, and a full 2.21M-position buffer of corpus positions is already a linear mix from 100% to 0% corpus over 34 epochs.
- Ladder: Stage 0 $0, Stage 1 $15 (at most $30), Stage 2 $20 (at most $40). Hard cap $75, each step behind a gate.
- The bar is **`ft2k`** (#1792 fine-tuned offline for 2,000 steps, 150 s, free), not #1792. If self-play cannot beat more offline training, we should not pay for it.

Names: `D12` is a 12x128 distilled from scratch, `N14` the 14x128 candidate. "Regret" is discs lost per move in search. "Close boards" are those with |margin| ≤ 16 (1,676 of the 2,000 in `flipsight-val-2k`).

## 1. Why the hand-offs lost strength

### What November measured

Setup: 4x64, 6x96 and 8x128, pre-trained on 16.6M positions labelled by a deterministic teacher (no label noise), cosine 1e-3 → 1e-4, then self-play at a constant 1e-4 with 128 visits. Elo against the starting network, 1,000 visits, 4x64 unless it says otherwise:

| Change to the hand-off | Elo | What it says |
|---|---:|---|
| as described, 20 epochs (4x64 / 6x96 / 8x128) | −69 / −56 / −31 | the failure |
| 100 epochs (4x64 / 6x96) | −59±7 / −58±7 | level from epoch 4–9 on: an equilibrium, neither a transient nor a slow rot |
| learning rate 1e-3 (6x96) | about −200 | grows with the learning rate |
| learning rate 3e-5 / 1e-5 | −19±22 / −17±10 | shrinks with it |
| buffer seeded / empty | −63±10 / −64±10 | **pre-filling the buffer: no effect** |
| 2-epoch warmup | −78±10 | **warmup: no help** |
| fresh Adam, constant 1e-4, but still the noise-free corpus | −17±23 | no clear loss without self-play labels |
| 256 / 512 visits | −58±11 / −51±11 | **more search: no help** |
| search value mixed in at 0.5 | −74 | no help |
| anchor at 0.5 to the teacher / to its own start | −51±11 / −41±11 | helps little (confounded by BatchNorm) |
| frozen BatchNorm / LayerNorm without statistics | −96±12 / −60±10 | **BatchNorm is not the root cause** |
| learning rate 1e-12, so only the statistics move | −44±13 | but swapping statistics can cost by itself |

The engine-set metrics missed the 60 Elo every time; regret there even improved 2–5%. Two things were never run: corpus positions in every batch for good, and an anchor without BatchNorm.

### Leading hypothesis: a noise floor set by the learning rate

With a constant step size, weights do not settle at the optimum but wander around it. The excess loss grows with (learning rate) × (variance of the gradient). Pre-training ended annealed, on labels with no noise. The hand-off raised both factors: a constant rate, and labels that are one game's outcome and 128-visit counts.

That predicts each row above: loss growing with the rate, a level reached in a few epochs and held, no interest in how the buffer or moments began, little help from deeper search (the outcome's noise stays), and little loss on noise-free labels at the same rate. It was never isolated, since no November arm was annealed again before it was judged.

The size of a step relative to the weights, not the nominal rate, is what to compare:

| Run | Learning rate | Update ratio (‖Δw‖/‖w‖ per step) |
|---|---:|---:|
| November post-training | 1e-4 | 1.4–1.8e-3 |
| #1791 | 5e-5 | 3.4e-4 |
| #1792, first / second part | 2.5e-5 / 1e-5 | 1.7e-4 / 6.9e-5 |
| D12 at the end of 10,000 steps | 2e-5 | 1.0e-4 |

So November ran 4–5 times hotter than #1791 and 20 times hotter than the end of #1792, and its mildest arm (1e-5, at about #1792's ratio) lost only 17±10. A reheat also shows in our own runs, in static metrics: GGS margin error 1.791 (#1780, annealed) → 1.826 (#1791, hot) → 1.798 (#1792, annealed). In search the same reheat is not visible: #1792 minus #1791 is +0.000±0.012 on close boards at 1k–8k visits.

### Which causes are still live for 12x128, 1,024/256 visits

| Cause | Live? | Why |
|---|---|---|
| Hot rate × label noise | **Yes, smaller** | ratio 4–5x lower, weights averaged over 8–16 epochs; outcomes as noisy as ever |
| Student's search worse than the corpus labels | **Yes, for D12 and N14** | measured below; not for `ft2k` |
| Little variety in the buffer | Partly | 34 epochs of games against November's 9; still 2.2M positions against 24.3M |
| Averaging window restarts | **Yes, new** | `move_the_average` uses `1 / min(average_epochs, 1 + epoch/10)`; a run from `.weights` is at epoch 0, so its first average *is* the raw weights, and 16 epochs are averaged only from epoch 150 on |
| Weight decay mismatch | Minor | distilled at 0.25–0.5, self-play at 0.0125–0.025; norms drift, and with them the update ratio |
| Different kind of target | **No, if we choose so** | corpus and #1792's own buffer match (measured): policy entropy 0.450 / 0.449, mean abs(search value − outcome) 1.29 / 1.28. Pre-training with the phase-decayed value or auxiliary heads would bring it back |
| Statistics swapped at epoch 1 | Possible, small | recomputed from self-play positions; costs nothing to test (0C) |
| Cold Adam, empty buffer | No | November, above |
| Too little search by itself | No | 512 visits did not help; now 1,024 |

### The target gap

Search improves on the raw policy of *whatever* network runs it, so self-play labels beat D12's raw output. But they compete with the corpus labels, which come from #1792 and #1780. Regret of each network's own 1,024-visit search on close boards, minus #1792's 0.174 (measured, paired 95% intervals):

| Network | 1,024 visits | Gap to #1792 |
|---|---:|---:|
| `ft2k` | 0.166 | −0.007±0.015 |
| #1780 | 0.192 | +0.018±0.023 |
| planes + best recipe, 10k steps | 0.224 | +0.051±0.032 |
| 1.5x MLP, 10k steps | 0.246 | +0.073±0.036 |
| 16x128, 10k steps | 0.253 | +0.079±0.033 |
| D12, 10k steps | 0.261 | **+0.087±0.034** |

For scale, #1792 at 256 visits is at 0.258. A positive gap does not by itself mean that strength falls; it means self-play teaches worse than free offline training does, until the gap closes. Hence the gate on it (G1) and the offline control (1D).

## 2. Plumbing: what exists, what is missing

### Works today, with no code

| Need | How |
|---|---|
| Start from a distilled network | `--from X.weights` (`Run::start`, `core/run.cuh`): epoch 0, empty buffer, zero moments, averaging window of 1 |
| Start from a full state | `--from <dir>`, a folder with a file `state` (`Run::branch`): weights, moments, average, statistics, buffer, epoch and settings taken over; new games. `--epochs` counts the state's own, so 80 more from epoch 100 is `--epochs 180`. Another `--buffer` is allowed. On Modal a local state is uploaded (717 MB with 2.21M positions) |
| Fill the buffer with the network's own games first | epochs at `--learning-rate 0 --passes 0.0625` (one step an epoch, no change to the weights) |
| Warm Adam's moments | an epoch at `--learning-rate 0 --passes 8`: `k_adamw` updates both moments and leaves the weights. Better than a warmup ramp, about $0.17 |
| Steps in the learning rate | `live` (`learning_rate`, `weight_decay`, `average_epochs` and `passes` are live). By whole epochs, and it may land a few late: #1792's, planned for 1,260, landed at 1,263 |
| Anneal corpus → self-play | a buffer full of corpus rows drains by 65,536 an epoch: 100% → 0% in 33.75 epochs at 2,211,840; 67 epochs at twice that |

### Missing

| Piece | Where | Size | When |
|---|---|---:|---|
| **Hand-off state tool** | new `games/othello/handoff_state.py`, on `write_state`, `SAMPLE` and `State` of `convert_state.py` and `Games.dense` of `dataset.py` | 80–100 lines + test | before 1A |
| **Duel between two networks** | new `games/othello/duel.cuh` and `duel.cu`, two `Search` objects playing in batches; templated on both networks | about 150 lines + test | before Stage 0 |
| Corpus share in every batch | `core/settings.cuh` (+4: `corpus`, live `corpus_share`); `core/run.cuh`: a second `Replay<G>` and a split draw in `take_steps` (+15–20) | + 40 of tests | only if 1B runs |
| Anchor to a frozen network | `core/trainer.cuh`: second network in PLAY mode, kernel adding λ·(softmax(out) − softmax(anchor)) to the output gradient under the legal mask; settings, run | 70–90 + 60 of tests; training 25–30% slower | only if 1A and 1B fail |
| Phase-decayed value online | `core/game.h` says of `search_value` that "no loss may read it", and it may be NaN; that rule, then `Margin::loss` in `games/othello/12x128/margin.cuh`, which reads the whole-number `labels[0]` | about 15 | not planned |
| Train and generate programs for N14 | `games/othello/14x128/{train,generate}.cu`, like `rays4x64/train.cu`, with `Net14x128Exp15Plus` | about 8 lines each | Stage 2 |
| Adam's moments saved by the distiller | `games/othello/distill/trainer.cuh` | about 20 | not needed: an epoch at rate 0 warms them |

Details that matter:

- **State tool.** Takes `.weights`, shard folders with shares, and settings; writes zero moments, average = weights, the chosen epoch, and shuffled rows, leaving out the last 4 shards of each source (the holdout). Shuffled, because the oldest rows leave first. Tensor order must come from the `.weights` header, not from `in_order()`, which only knows the names of 12x128. Set **epoch = 100** so that the averaging window starts whole (`1 + epoch/10` ≥ 8).
- **Feasibility is checked.** A tensor list built from `001310.weights` equals the one in #1792's state; rows from shard `000000` of the FlipSight set convert with policies summing to 1 and no mass on illegal moves. For the variants a mismatch fails loudly when the state is read.
- **Corpus share.** Statistics must still be drawn from self-play alone, and at share 0 no extra random number may be drawn, so that runs stay bit-identical. Actors get every file a flag names: keep a corpus file under about 4M rows (1.2 GB).
- An outside program can also feed corpus positions as if it were an actor (`core/exchange.h`), without C++, but the share is then only approximate. Not recommended.

## 3. Stages

Fleet and price as for #1792: one H100 learner, nine L40S actors, $30.84 an hour, about 20 s and **$0.167 an epoch**, plus about $1.3 to start. An epoch is 65,536 new positions × 8 passes / 4,096 = 128 steps. Local steps take 73 ms for 12x128 on the RTX 5080. One seed per arm; repeat only a close call that changes a decision.

### Stage 0: free diagnostics on the 5080 (about 40 GPU minutes)

All from `ft2k`, batch 4,096, plain visits + outcome targets, 50/50 data. Judged hot and annealed.

| Arm | Recipe | Isolates |
|---|---|---|
| **0A** reheat | `--from ft2k --lr 5e-5 --lr-schedule constant --warmup-steps 0 --weight-decay 0.025 --average-epochs 8`, 4,352 steps (34 epochs' worth, 5.3 min); then 2,000 steps of cosine 5e-5 → 5e-6 | learning rate × outcome noise, no self-play at all |
| **0B** small window | as 0A, on 2.2M positions only (about 28 + 28 shards), 4,320 steps = 8 passes | variety in the buffer |
| **0C** statistics | `build/12x128 --from ft2k.weights --epochs 1 --learning-rate 0 --passes 0.0625` (about 5 min) | the swap of BatchNorm statistics |

Reading it:

- **0A falls and recovers once annealed:** the noise floor is real. Hot checkpoints are then never judged, and Stage 1 keeps its schedule.
- **0A falls and stays down:** halve Stage 1's first learning rate.
- **0A holds, 0B falls:** variety matters. Use a 4.42M buffer (67-epoch anneal) in 1A, still without code.
- **Both hold:** any loss in Stage 1 comes from the self-play labels.
- **0C below −15 Elo:** start with enough epochs at rate 0 to fill the buffer with self-play before any statistics are taken, or fix this first.

### Stage 1: does a hand-off hold, same architecture?

**Start network (free, about 50 min):** D12, 40,000 steps from scratch, cosine 5e-4 → 5e-6, outcome and plain visits, no auxiliary heads, 50/50 data. At 10,000 steps the policy KL is already 0.635 on training data against 0.733 on the holdout, so watch the holdout: if it turns up, take the best checkpoint.

It starts from scratch and not from `ft2k` because an online gain over `ft2k` would be about 0.01 discs, the limit of what we can resolve, and because Stage 2's network has to start from scratch too.

**Schedule, fixed in advance** (learning-rate changes need approval as part of this plan, and no agent changes them during the run):

| Epochs after the hand-off | Learning rate | Weight decay | Averaged epochs |
|---|---:|---:|---:|
| 0–1 (moments and statistics only) | 0 | 0.025 | 8 |
| 1–40 | 5e-5 | 0.025 | 8 |
| 40–60 | 2.5e-5 | 0.0125 | 12 |
| 60–80 | 1e-5 | 0.005 | 16 |

Everything else as #1791: 1,024/256 visits, full share 0.25, opening share 0.5, head weight decay 0.15, 8 passes, buffer 2,211,840. Check the update ratio in epoch 2: it should be about 2.5e-4 and no more than 3.4e-4. If it is more, stop and ask; do not tune on the way. Keep epochs 0, 10, 20, 34, 50, 60 and 80.

| Arm | What | Cost | Runs if |
|---|---|---|---|
| **1A** seeded hand-off | state tool: buffer full of corpus rows (50/50), epoch 100, schedule above, 80 epochs | **$14.6**, about 28 min | G1 passes |
| **1D** offline control | D12 for the same 10,240 steps with the same rates, decays and averages, on the corpus | $0, 12.5 min | always |
| **1B** corpus for good | 1A + 50% of every batch from a 4M-row corpus file, to 0 over epochs 40–60 | $14.6, about 28 min, and the C++ above | 1A fails *and* its curve breaks as the seeds leave |
| **1E** anchor | 1A + λ = 0.25 to D12, to 0 by epoch 40 | $14.6 and 25–30% more learner time | 1A and 1B both fail; needs a new decision, outside the $75 |

1A bundles every cheap protection on purpose: the question is first whether *any* hand-off holds. It still says something about the cause, because the corpus share is known at each epoch. Falling at once points to the learning rate or statistics; holding to epoch 34 and then falling points to the self-play labels or variety.

Not run: a cold hand-off from `.weights`. It would cost about $8 to show a failure we have seen, and no outcome would change the next step.

### Stage 2: does a better architecture pay?

**Network:** `14x128_exp15_plus` (`Net14x128Exp15Plus`): 14 layers, 1.5x MLP, 8 board planes, 8 queries and 10 phases in the value head. Estimated at 58–59 s for the 2k × 8k search curve, against 53.4 s for 12x128 (+10%). Fall back to `13x128_exp15_plus` if it measures above +12%.

How sure is the architecture gain? Not very. At 10,000 steps, 1k–8k visits, against the 12x128 baseline (measured; negative is better):

| Change | All boards | Close boards |
|---|---:|---:|
| 8 planes | −0.015±0.019 | −0.013±0.020 |
| 1.5x MLP | −0.012±0.019 | +0.002±0.019 |
| richer value head | −0.009±0.018 | −0.006±0.017 |
| 16 layers | −0.003±0.018 | +0.003±0.018 |
| planes + best recipe | −0.016±0.019 | −0.009±0.019 |

None is beyond noise. So N14 earns its self-play offline first:

1. Train N14 for 40,000 steps with D12's recipe (about 1 h, $0). Compare it with D12 at equal steps.
2. If G3 passes: the winning Stage 1 recipe for 100 epochs (60 / 20 / 20), **about $18–20**, 35–40 min.
3. Extend by 100 epochs ($18–20) only if the cooled network is still gaining by G5.

Shipping is a separate cost: donnager has no kernels for the planes, the 1.5x MLP or the richer head. Write them only after G4 passes.

## 4. How networks are judged

**Verdicts come from two measurements, and both are needed.**

1. **Duel:** 2,000 games at 1,024 visits each, paired: every opening played with both colours, half FlipSight and half GGS openings, none used for training starts. Report Elo with a 95% interval over opening pairs, and mean disc margin. About ±14 Elo; 4,000 games give about ±10. About 4 min on the 5080, estimated from network speed.
2. **Search regret on close boards:** `flipsight-val-2k`, mean over 1k, 2k, 4k and 8k visits, paired with the reference on the same boards (`flipsight_eval/eval_slices.py`).

Supporting, never deciding: GGS-1k regret, 4+ disc blunders, the target gap at 1,024 visits.

Rules against fooling ourselves:

- **Close boards lead; all 2,000 boards are reported beside them.** Average discs lost once picked a network for donnager that was 63 Elo *worse*, by gaining in decided positions.
- **Leave board 498 out as well.** It has a best margin of −32 and 43 empties, and #1792 loses 10.5 discs on it while others lose none. `ft_1792_clean_5k` leads #1792 by 0.016±0.014 on all boards, 0.011±0.010 without 498, and 0.006±0.009 on close boards. Plain `ft2k` leads by 0.011–0.012±0.010 on all three. No verdict may rest on one board: report the largest change from leaving any one out.
- **Like with like:** annealed against annealed. A hot checkpoint can stop a run but never pass or fail a recipe.
- **Static metrics only raise alarms:** a holdout policy KL or margin error more than 10% up on the start, for 5 epochs, means look at the run. They missed 60 Elo in November and misranked several runs in this sweep.
- **What can be resolved:** about 0.010 between near relatives (per-board spread 0.21), about 0.025 between networks trained apart (0.51). A smaller threshold means nothing.
- **Fresh boards for the final claim.** More than 40 networks have been compared on `flipsight-val-2k`. Confirm finalists on a second set from `build_val_set.py` with another `--seed`.

## 5. Predictions

Written before any run. Elo by duel against the named reference; ranges are about 80% intervals.

| Arm | Prediction | Centre | Confidence |
|---|---|---:|---|
| 0A hot, against `ft2k` | −25 to −5 | −12 | medium |
| 0A annealed, against `ft2k` | −5 to +15 | +5 | medium |
| 0B hot / annealed, against `ft2k` | −40 to −10 / −20 to +5 | −20 / −7 | low / medium |
| 0C, against `ft2k` | −10 to +10 | 0 | medium-high |
| D12 at 40k steps, 1k–8k, close boards | 0.17 to 0.20 (10k: 0.209; #1792: 0.146) | 0.185 | low |
| D12 at 40k steps, target gap | +0.02 to +0.07 | +0.045 | low |
| 1A hot, epoch 40, against D12 | −10 to +30 | +10 | low |
| 1A cooled, epoch 80, against D12 | +15 to +60 | +35 | low-medium |
| 1D, against D12 | 0 to +20 | +10 | medium |
| 1B minus 1A, if it runs | −10 to +25 | +5 | low |
| N14 against D12, both offline at 40k | 0 to +40 | +15 | low |
| N14 after 100 epochs, against `ft2k` | −70 to +30 | −20 | low |

Chances: 1A beats D12 after cooling, 70%; loses more than 15 Elo, 20%; beats 1D, 60%. N14 beats `ft2k` after one leg, 25–30%. From scratch, #1792's line took 1,310 epochs, about $219 at today's price, so a clear miss on the first leg would be no surprise.

**What would refute the leading hypothesis:** 0A holds its strength while hot (above −5), *and* 1A falls during its first 10 epochs with the buffer still 70% corpus. Then look at statistics and averaging before spending anything more.

## 6. Gates, and when to stop

| Gate | Go on if | Otherwise |
|---|---|---|
| **G0**, before any dollar | the duel tool puts a network against itself within ±14 Elo; 0A annealed ≥ −10; 0C ≥ −15; schedule approved | fix the cause, run Stage 0 again |
| **G1**, before 1A | D12's target gap ≤ +0.06 (central value; the interval is about ±0.03) and holdout loss not rising | offline training is the better and free teacher: train longer, up to 100,000 steps; then decide again |
| **Stop 1A early** | | duel at epoch 20 or 40 ≤ −40 Elo against D12, loss not finite, or GPU starvation |
| **G2**, 1A passes | cooled e80 against D12: duel's lower bound > 0 **and** close-board regret not worse by more than 0.010; **and** it beats 1D in the duel (centre ≥ +10) | lost against D12 and fell after epoch 20–34: build and run 1B. Lost from the start: back to Stage 0. Beat D12 but not 1D: **stop, distil instead** |
| **G3**, before N14 self-play | G2 passed; N14 beats D12 offline by ≥ 0.015 on close boards or ≥ +25 Elo; its target gap ≤ that of the D12 that succeeded; search cost ≤ +12% | no self-play for N14; keep the architecture work offline |
| **G4**, N14 wins | cooled N14 against `ft2k`: duel's lower bound > 0 at equal visits **and** centre > 0 at equal time **and** close-board regret not worse; holds on the fresh set | no kernels written |
| **G5**, extend N14 | G4 missed, but cooled N14 gained ≥ +25 Elo over its start and is within 30 of `ft2k` | stop |

| | Likely path | Most |
|---|---:|---:|
| Stage 0 | $0 | $0 |
| Stage 1 | $14.6 | $29.2 (1A + 1B) |
| Stage 2 | $20 | $40 |
| **Total** | **$35** | **$69, capped at $75** |

Set `--dollars 17` on each Stage 1 run and `--dollars 22` on each Stage 2 leg, so that a slow fleet cannot pass the cap unseen.

**Order of work:** duel tool → Stage 0 → D12 and 1D → state tool → 1A → decide. Everything before 1A is free, and it can already end the plan.

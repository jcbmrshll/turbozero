# PufferLib 5.0 Optimization Audit for turbozero

Audit of [PufferAI/PufferLib](https://github.com/PufferAI/PufferLib) (`5.0` branch, commit `64e4570`) against `turbozero` (`jcb/cuda-learner-prototype`, commit `721901fe`).

## Summary

PufferLib 5.0 is a pure C/CUDA RL library (~10k lines in `src/` plus per-env CUDA encoders in `ocean/`) with no PyTorch or JAX dependency, making its kernel, cuBLAS, CUDA graph, and memory architecture directly comparable to `turbozero`'s C++/CUDA rewrite.

The short answer: **`turbozero` is already ahead of PufferLib in several areas** (L2-cache tiling with startup hardware auto-tuning, AVX-512/AVX2 CPU GEMM, float64 gradient checking, and `<5s` incremental test builds), and PufferLib's headline millions-of-SPS numbers come largely from tiny MLP/MinGRU policies and GPU-resident physics/Atari environments without MCTS — not a hidden 2x magic trick we missed.

That said, PufferLib 5.0 uses **a dozen concrete CUDA and systems techniques that `turbozero` does not use yet**. Most are small, low-risk changes that fit `turbozero`'s rules (bit-determinism, float64 gradient checks, small code) and target real overhead in `12x128` training, self-play, and profiling.

### Stack-ranked recommendations

| Priority | Technique from PufferLib 5.0 | Where it applies in `turbozero` | Expected impact | Effort / risk |
|---|---|---|---|---|
| **1** | Explicit cuBLAS workspaces per stream (`cublasSetWorkspace`) | `core/gemm.h`, `games/othello/shared.cuh` | Medium — unlocks split-K and workspace-backed Tensor Core GEMMs inside CUDA graphs (currently restricted to 0-workspace kernels on skinny GEMMs like `gates`, `film`, `heads`, `margin_w`) | Tiny (~5 lines), zero risk |
| **2** | Fuse BF16 weight mirror into optimizer + hoist/skip `k_cast` & `k_norm` in `PLAY` mode | `core/trainer.cuh`, `games/othello/12x128/network.cuh`, `games/othello/network.cuh`, `games/connect_four/network.cuh` | Medium — fixes `12x128` `PLAY` running `k_cast` (813k weights, 4.88 MB) and `k_norm` **twice** per 1024-board eval via recursive tiling; eliminates redundant weight cast on every train step and every play batch | Small, low risk |
| **3** | Side-stream `dW` / `dX` overlap inside backward CUDA graphs (`puf_mm_tn_async_after` + `puf_dw_join`) | `core/gpu.h`, `games/othello/shared.cuh`, `games/othello/12x128/network.cuh` | Medium — overlaps skinny `dW` GEMMs with `dX` and bandwidth-bound backward kernels inside the same CUDA graph while staying bit-deterministic | Medium (requires `cudaStreamCaptureModeThreadLocal` + avoiding `tile_b` overwrite) |
| **4** | Per-block shared-memory hot-row aggregation for fixed-point table backward | `games/othello/12x128/patterns.cuh` (`k_patterns_back`) | Medium (when pattern tables are enabled) — collapses L2 atomic serialization on hot Othello patterns (empty edges/corners) across 4.2M `atomicAdd`s/step | Small–medium, preserves bit-determinism |
| **5** | Warp-per-sample coalescing + fused loss/metrics + 1-pass online softmax | `core/replay.cuh` (`k_draw`), `core/heads.cuh` (`Policy::loss`, `k_head_losses`), `core/trainer.cuh` (`k_measure`), `core/search.cuh` (`k_answers`) | Small–medium — eliminates 304-byte strided uncoalesced warp loads on 65-action Othello samples, drops double `exp()` and back-to-back sample reads | Small, clean |
| **6** | Profiling harness: `nsys --cuda-graph-trace=node` + SQLite kernel bucketizer + `%globaltimer` in-graph stamps | New `profile.sh`, optional `--profile` (`cudaProfilerStart/Stop`), `core/trainer.cuh` | High leverage for future tuning — attributes exact GPU time per kernel *inside* captured CUDA graphs with zero overhead when off | Small, zero risk |
| **7** | `float`-only SFU math intrinsics (`rsqrtf`, `__expf`, `__fdividef`, `fmaf`) via `real.h` | `core/real.h`, `games/othello/12x128/kernels.cuh`, `games/othello/shared.cuh`, `core/heads.cuh` | Small–medium — replaces 20–40 instruction IEEE libm calls in `bf16`/`float32` while keeping `float64` exact for gradient checks | Small, verify bf16 precision check |
| **8** | Deterministic tree / warp-shuffle reduction in `block_sum` | `core/gpu.h:91` (`block_sum`) | Small — replaces thread-0's 256-iteration serial loop in `k_adamw` and `k_report` with 8-step `O(log N)` deterministic reduction | Tiny (~15 lines), bit-deterministic |
| **9** | In-place buffer aliasing in backward + skipping train allocations in `PLAY` mode | `games/othello/network.cuh`, `games/connect_four/network.cuh`, `games/othello/12x128/network.cuh` | VRAM win (~250–350 MB in `12x128` train; cuts `4x64` & Connect Four `PLAY` VRAM sharply) + warmer L2 | Small |
| **10** | Full-step CUDA graph capture (device scalar pointers), `cudaEventDisableTiming`, `ccache` in `toolchain.sh`, GPU `move_average` | `core/trainer.cuh`, `core/search.cuh`, `core/run.cuh`, `toolchain.sh` | Small per-step win + much faster rebuilds across git worktrees (`ccache`) | Small |
| **11** | Pre-multiplied fused pattern table (`T_fused = table @ matrices`) in `Mode::PLAY` | `games/othello/12x128/patterns.cuh` | Small today (~5% of `12x128` play), larger if pattern tables widen | Medium |
| **12** | Algorithmic / architectural experiments: Muon optimizer (batched Newton-Schulz), Cleanba 2-slot single-GPU async pipelining, multi-GPU NCCL DP | `core/trainer.cuh`, `core/run.cuh` | Potentially large (Muon for sample efficiency; 2-slot async for CPU-solver-bound `4x64` runs) | High — separate experiments |

---

## Tier 1 — High-ROI techniques to borrow first

### 1. Explicit cuBLAS workspace per stream (`cublasSetWorkspace`)

**PufferLib (`src/algo.cu:85-106`, commit `1cb95a8`):** Every CUDA stream gets its own `cublasHandle_t` bound once with a dedicated 4 MB workspace:

```cpp
cublasCreate(&cs->handle);
cudaMalloc(&cs->workspace, 4 * 1024 * 1024);
// Set the stream first: cublasSetStream resets the workspace.
cublasSetStream(cs->handle, stream);
cublasSetWorkspace(cs->handle, cs->workspace, ws_bytes);
cublasSetMathMode(cs->handle, CUBLAS_DEFAULT_MATH);
```

**turbozero today:** Neither `core/gemm.h:16-19` (`Blas`) nor `games/othello/shared.cuh:267-270` (`othello::Layers`) calls `cublasSetWorkspace`.

**Why it matters:** Inside `cudaStreamBeginCapture`, cuBLAS cannot call `cudaMalloc` to acquire scratch space. Without a user-supplied workspace, cuBLAS is forced onto 0-workspace GEMM algorithms — which disables split-K and some Ada/Hopper/Blackwell Tensor Core kernels on skinny shapes (small `M` or `N`, large `K`), such as:
- `W::gates` backward (`C=128, GATES=8, K=32768`),
- `W::film` (`2*MIXED=32, 2*U=512, K=4096`),
- `W::heads`, `W::margin_w`, `W::pool_linear`, `W::pass_w`, and `PLAY`-mode batches.

**Watch out for PufferLib's commit `1cb95a8` trap:** `cublasSetStream` silently resets the attached workspace, so `cublasSetWorkspace` must always be called *after* `cublasSetStream`.

---

### 2. Fuse BF16 weight mirroring into the optimizer, and stop re-casting frozen weights in `PLAY` mode

**PufferLib (`src/algo.cu:982-992`, commit `64e4570`):** `muon_weight_update` writes the updated `fp32` master weight and immediately mirrors it into the `bf16` compute parameter buffer in the same thread (`if (param != NULL) param[idx] = from_float(w)`), eliminating a separate cast kernel and a full read+write pass over all weights.

**turbozero today:**
1. In `TRAIN` mode, `k_adamw` (`core/trainer.cuh:56`) updates `state.weights` (`real_t`), and then at the start of the next `forward()`, `k_cast` (`games/othello/12x128/network.cuh:110`, `games/othello/network.cuh:69`, `games/connect_four/network.cuh:252`) reads all weights back from global memory and writes `cast` (`compute_t`).
2. Worse, in `12x128` `Mode::PLAY`, `RayNetwork::forward` (`games/othello/12x128/network.cuh:85-110`) tiles large play batches (`count > boards_a_tile`) by calling `forward()` **recursively**:
   - With the default `--play-batch 1024` and `--tile 512`, every 1,024-board self-play evaluation runs `k_norm` (twice) and `k_cast` over all `W::cast = 813,056` weights (**4.88 MB** traffic each time = **9.76 MB** per eval) **twice** — even though weights and BN statistics do not change for the entire epoch (thousands of self-play batches).

**What to do:**
- Immediate fix in `12x128/network.cuh`: split `forward` into a top-level entry (which prepares `norm` and `cast` once) and a tiled inner helper, or better, expose an optional weight-prepare hook / cache the `(weights, statistics)` pointer pair in `Mode::PLAY` (invalidated whenever `Search::set_network` changes weights) so `k_cast` and `k_norm` run **once per epoch** instead of twice per batch.
- For `TRAIN` mode: allow `k_adamw` (or a thin optional `compute_t*` mirror buffer registered by the network) to write the `bf16` copy while each weight is already in a register.

---

### 3. Side-stream `dW` / `dX` overlap inside backward CUDA graphs

**PufferLib (`src/algo.cu:78-184`, `543-552`, `791-795`, `836`):** During linear backward, `dW = dY^T @ X` (`puf_mm_tn`) does not feed the upstream chain (`dX = dY @ W`) and is only needed when the optimizer runs. PufferLib creates a dedicated non-blocking stream `g_dw_stream` with its own `cublasHandle_t` + 4 MB workspace and two `cudaEventDisableTiming` events:

```cpp
void puf_mm_tn_async_after(Prec* a, Prec* b, Prec* out, cudaStream_t main_stream) {
    cudaEventRecord(g_main_ready, main_stream);
    cudaStreamWaitEvent(g_dw_stream, g_main_ready, 0);
    puf_mm_tn(a, b, out, g_dw_stream);
}
void puf_dw_join(cudaStream_t consumer) {
    cudaEventRecord(g_dw_done, g_dw_stream);
    cudaStreamWaitEvent(consumer, g_dw_done, 0);
}
```

**Why this works cleanly in `turbozero`:**
- **Inside CUDA graphs:** CUDA stream capture automatically records cross-stream `cudaEventRecord` / `cudaStreamWaitEvent` edges into a single multi-stream `cudaGraphExec_t` DAG.
- **Bit-deterministic:** Each layer writes its `dW` to a disjoint slice of `grads`, and giving `g_dw_stream` its own `cublasHandle_t` avoids handle-sharing nondeterminism. (Note `core/gemm.h:14` currently warns about multiple streams only because `Blas` owns one `cublasHandle_t`.)
- **Where it helps in `12x128/network.cuh`:**
  - *Immediate (no buffer changes):* non-tiled head/margin/FiLM/pattern GEMMs (`W::margin_w`, `W::hidden_w`, `W::phase`, `W::pool_linear`, `W::pass_w`, `W::film(i)`, `W::patterns`) are skinny and do not saturate 84–142 SMs on RTX 5080 / L40S / H100. Offloading their `dW` to `g_dw_stream` lets them overlap with `dX` and the following elementwise/BN kernels.
  - *Inside the 12 block tile loops (`W::project`, `W::expand`, `W::gates`):* currently `W::project` (`network.cuh:292-293`) overwrites `tile_b` immediately in the `dX` GEMM right after `weights_grad`, and `tile_a`/`tile_b` are reused on the next tile. Adding a third tile buffer (or double-buffering `tile_a`/`tile_b`, ~16–32 MB for `tile=512`) lets `weights_grad` overlap with `dX` + `k_hidden_back` / `k_mix_back` / `k_back_sums` on every tile.
- **Prerequisite in `core/gpu.h:78`:** Change `cudaStreamBeginCapture(stream(), cudaStreamCaptureModeGlobal)` to `cudaStreamCaptureModeThreadLocal` (as PufferLib does at `src/pufferl.cu:891, 1349, 1606`). `Global` mode forbids any other thread/stream from touching CUDA APIs during capture and would also block any future multi-stream overlap.

---

### 4. Per-block shared-memory hot-row aggregation for `k_patterns_back`

**Both repos independently solved deterministic sparse table backward with the same trick:** 64-bit integer fixed-point `atomicAdd` (`games/othello/12x128/patterns.cuh:102` using `TABLE_UNITS = 1ll << 44`, vs PufferLib's `ocean/nmmo3/nmmo3.cu:32`, `ocean/craftax/craftax.cu:20`, and `ocean/nethack/nethack.cu:1627` using `FXP = 2^24`), because integer addition is associative regardless of atomic ordering.

**What PufferLib adds (`ocean/nethack/nethack.cu:1627-1745`):**
- On a large vocabulary with heavily skewed frequencies (in NetHack, floor/wall/unexplored glyphs are ~80% of cells; in Othello, empty edges, empty corners, and common opening configurations dominate across 4,096 boards × 8 symmetries), direct global 64-bit `atomicAdd` serializes across SMs in L2 cache.
- PufferLib aggregates hot rows into per-block `__shared__ long long acc_s[HOT][DIM]` and flushes once per block to global memory (while cold rows bypass straight to global atomics).
- In `nh_fxp_add_rows_kernel` (`nethack.cu:1730`), it also guards the integer-to-float flush + re-zero by `counts[row] > 0`, avoiding zeroing and sweeping untouched table rows every step.

**How it maps to `games/othello/12x128/patterns.cuh:100-136`:**
- Today `k_patterns_back` issues `4096 * 64 * 16 = 4.19M` direct global 64-bit `atomicAdd`s per step, and `cudaMemsetAsync` + `k_table_grads` clears and sweeps all `74,358 * 16` entries (`9.5 MB` memset + `9.5 MB` read + `4.75 MB` write = ~24 MB traffic/step).
- Each block handles `PATTERN_BOARDS = 16` boards (1,024 pattern row updates). A small per-block shared-memory accumulator (e.g., 32–64 hot rows × 16 `long long` = 4–8 KB, either static for all-empty / sparse patterns or a tiny direct-mapped smem cache per block flushed on eviction/end) collapses hot-row L2 contention without changing a single bit of the final sum.

---

### 5. Warp-per-sample coalescing + fused loss/metrics + 1-pass online softmax

**PufferLib:**
- `zero_term_state` (`src/pufferl.cu:742-758`, commit `64e4570`): assigns **one warp per agent** instead of one thread per element, giving coalesced contiguous lane writes and zero intra-warp divergence.
- `breakout_compute_observations_coop` (`ocean/breakout/breakout.cu:191-215`): cooperative multi-lane coalesced writes across adjacent feature indices.
- `ppo_discrete_logsumexp` (`src/algo.cu:1427-1443`): **1-pass online softmax** (tracks running `max_logit` and rescales `sum *= __expf(old_max - new_max)` while caching logits in registers).
- `ppo_loss_compute` (`src/algo.cu:1505-1589`): computes policy loss, value loss, entropy, KL, gradients, and per-block partial sums in **one kernel**, eliminating intermediate per-sample loss/metric buffers.

**turbozero today:**
- `k_draw` (`core/replay.cuh:41-57`): launches **1 thread per `Sample<G>`**. For Othello, `sizeof(Sample<Othello>) = 304` bytes (`policy[65]` = 260 bytes). Adjacent threads in a warp read `from.policy[a]` and write `to.policy[turned]` at a **304-byte stride** (32 distinct cache lines per float!). Using 1 warp (32 lanes) per sample reads/writes all 65 floats in 3 coalesced 128-byte transactions.
- `k_head_losses` (`core/heads.cuh:98`) + `k_measure` (`core/trainer.cuh:79`):
  - Two separate kernels read the same 4,096 `Sample<G>` structs and `outputs` back-to-back, both at 1 thread/sample (260- and 304-byte warp strides).
  - `Policy::loss` (`core/heads.cuh:35-51`) loops over `logits[0..64]` **three times** from global memory and computes `exp(logits[a] - most)` **twice** per legal action (once in the sum loop, once in the grad loop).
  - Both write intermediate global arrays (`losses` and `measures`) that `k_report` (`core/trainer.cuh:96`) immediately reduces. Fusing `k_head_losses` + `k_measure` with block-level reduction (and caching `exp` or using 1-pass online softmax in `Policy::loss`) cuts memory traffic and kernel launches.
- `k_answers` (`core/search.cuh:45-57`): also 1 thread/position copying 65 floats at 260-byte stride on every `PLAY` batch.

*(Note on magnitude: for `12x128` at 63 ms/step, these kernels are a small fraction of total step time, likely <1 ms combined; they matter proportionally more on `4x64` at 9 ms/step and Connect Four at 8.4 ms/step. Profile first with item #6 to confirm exact savings.)*

---

### 6. Profiling harness: `nsys --cuda-graph-trace=node` + SQLite bucketizer + in-graph `%globaltimer`

**PufferLib:**
- `profile.sh`: runs `nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node --sample=none --trace=cuda,nvtx`, exports to SQLite, and runs a 40-line `sqlite3` query grouping every kernel launch (including kernels *inside* CUDA graphs!) into semantic buckets (`matmul`, `scan`, `loss`, `copy_cast`, `optimizer`, plus an "ungrouped leftovers" top-15 table).
- `cudaProfilerStart()` / `cudaProfilerStop()` gated behind a flag so captures exclude startup, warmup, autotuning, and CUDA graph recording.
- `puf_stamp` (`src/pufferl.cu:1487-1491`): a 1-thread kernel executing `asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));` placed inside captured CUDA graphs, because `cudaEventElapsedTime` cannot timestamp events inside a CUDA graph.

**turbozero today:** Has `games/othello/bench.cu` and wall-clock epoch timers (`selfplay_seconds`, `train_seconds`, `other_seconds`), but no automated kernel-level profiler that sees inside CUDA graphs. Adding a small `profile.sh` and `--profile` flag (`cudaProfilerStart/Stop` around a few epochs) immediately gives exact per-kernel attribution on RTX 5080, L40S, and H100 before spending time hand-tuning any kernel.

---

## Tier 2 — Moderate wins and cleanups

### 7. Fast-math SFU intrinsics for `float` guarded in `core/real.h`

**PufferLib (`src/algo.cu:221-227`, `1439-1442`, commit `64e4570`):** Uses `__fdividef(1.0f, 1.0f + __expf(-x))` for `sigmoid`, `fmaf(w, b - a, a)` for `lerp`, and `__expf` / `__logf` in softmax and loss kernels.

**turbozero today:** Because every kernel compiles in both `float64` (gradient check) and `float` (`bf16`/`float32`), kernels use generic `1 / sqrt(...)`, `exp(...)`, `log(...)`, and `1 / (1 + exp(-v))` (`core/heads.cuh:40-49`, `games/othello/shared.cuh:78`, `games/othello/12x128/kernels.cuh:6`, `games/othello/12x128/margin_head.cuh:16-34`). In CUDA `float`, these compile to full-precision IEEE software paths instead of single-cycle SFU instructions.

**Clean fix:** Add `fast_exp`, `fast_log`, `fast_rsqrt`, `fast_sigmoid` overloads in `core/real.h` that dispatch to `__expf`, `__logf`, `rsqrtf`, `__fdividef(1.0f, 1.0f + __expf(-x))` when `real_t` is `float` and keep standard `exp`/`log`/`1/sqrt` when `real_t` is `double`. Float64 gradient checks stay untouched; `bf16` checks verify the 5% output / 60% grad tolerance holds.

---

### 8. Deterministic tree / warp-shuffle reduction in `block_sum`

**PufferLib (`src/pufferl.cu:266-283`, `ocean/osrs/osrs_entity_encoder.cu:218-235`):** Uses either a deterministic `O(log N)` shared-memory tree reduction (`block_reduce_sum`) or a 2-stage `__shfl_down_sync` warp reduction + warp-0 reduction (also bit-deterministic because lane order is fixed).

**turbozero today (`core/gpu.h:90-99`):** `block_sum<256>` writes 256 values to shared memory, then **thread 0 serially loops 256 times** while 255 threads sit idle. This runs in every block of `k_adamw` (`core/trainer.cuh:73`) and `k_report` (`core/trainer.cuh:107`). Replacing the serial loop with a deterministic tree reduction (or warp shuffle for scalar/struct fields) cuts reduction latency from ~256 dependent adds to 8 steps while staying 100% bit-deterministic (and keeping the same `bool block_sum<THREADS>(T&)` signature; CPU `core/cpu.h` is unaffected).

---

### 9. In-place buffer aliasing & skipping training allocations in `Mode::PLAY`

**PufferLib (commit `64e4570`, "-20% VRAM, +15% speed"):** Aggressive in-place overwrites in backward (`combined_bufs` -> `grad_combined`, `scan_h` -> `grad_input`, `grad_logits` holds `logp` between forward and loss, `concat` -> `grad_concat`) and strict separation of rollout vs training buffers (`arch_reg_rollout` vs `arch_reg_train`).

**turbozero today:**
- `OthelloNetwork` (`games/othello/network.cuh:29`) and `ResidualNetwork` (`games/connect_four/network.cuh:229`) both accept a `Mode` parameter and **ignore it**, allocating every layer's saved activation and every gradient buffer (`gtrunk`, `gheads`, `gc`, `gh`, `trunk_grad`, `inner_grad`) even in `Mode::PLAY`! (`RayNetwork` already handles `Mode::PLAY` properly.)
- In `RayNetwork` `TRAIN` mode (`games/othello/12x128/network.cuh:66-76`), `gheads` (100 MB), `gc` (67 MB), `gh` (134 MB), `ggates` (17 MB), and `ggrid` (17 MB) are allocated separately despite non-overlapping lifetimes. Aliasing them onto one shared gradient scratch buffer saves ~200–300 MB of VRAM and keeps L2 warmer. (Note: unlike PufferLib's norm-free MinGRU, `turbozero`'s BatchNorm needs full-batch `gh`/`gc` across tiles before `ready()` completes, so those cannot be shrunk to a single tile — only aliased against each other.)

---

### 10. Smaller systems wins: full-step graph capture, `cudaEventDisableTiming`, `ccache`, GPU `move_average`

- **Device scalar pointers for full-step CUDA graphs (`src/pufferl.cu:1577-1595`, `src/algo.cu:982`):** PufferLib stores changing scalars (`lr`, `ent_coef`) in 4-byte device memory updated via `cudaMemcpyAsync` before `cudaGraphLaunch`, allowing `k_adamw` / `muon_step` to live inside the same graph. In `core/trainer.cuh:148-169`, `k_debias`, `k_running`, `k_adamw`, and `k_report` run outside `graph` (4 extra ungraphed launches/step; minor on `12x128`, ~5–10 µs on `4x64`/Connect Four).
- **`cudaEventDisableTiming` (`src/algo.cu:120-121`):** `core/search.cuh:86` creates `g.answered` with plain `cudaEventCreate(&g.answered)` even though it is only used for `cudaEventSynchronize`, never `cudaEventElapsedTime`. Passing `cudaEventDisableTiming` removes GPU timestamp overhead on every self-play batch sync.
- **`ccache` for `nvcc` (`build.sh:408-412`):** PufferLib wraps `nvcc` with `ccache` (`CCACHE_COMPILERCHECK=content`, `CCACHE_BASEDIR`). In `turbozero`, every fresh armada worktree or branch switch currently pays a 6.4–6.7 s full rebuild of all 18 test binaries (`test.sh`). Optional `ccache` detection in `toolchain.sh` would make cross-worktree test builds near-instant.
- **GPU `move_average`:** `core/run.cuh:177` currently pulls `trainer.state.weights` to the host (`to_host`), runs a single-threaded CPU EMA + L2 renormalization loop (`core/trainer.cuh:250`), and pushes `gpu_average` back (`to_device`). Doing EMA on-device avoids the sync and host round-trip (small in absolute terms — a few ms/epoch — but cleaner).
- **128-bit (`uint4`) copies in `k_around` / `k_cast`:** PufferLib packs 8 `bf16`s into `uint4` (`src/algo.cu:1615`, `ocean/nmmo3/nmmo3.cu:162`). Connect Four's `k_around` (`games/connect_four/network.cuh:49`) currently copies `uint64_t` (8 bytes) instead of `uint4` (16 bytes), and `k_cast` copies scalar 1-element-per-thread.

---

### 11. Pre-multiplied fused pattern table (`T_fused = table @ matrices`) in `Mode::PLAY`

**PufferLib (`ocean/nethack/nethack.cu:65-72, 116-120`):** Instead of gathering 32-dim embeddings per cell and running a linear layer per cell, NetHack pre-multiplies `T = E @ W^T` once per forward and gathers directly from `T`.

**How it applies to `games/othello/12x128/patterns.cuh`:**
In `k_patterns`, every board multiplies each looked-up 16-dim pattern row by `matrices[s]` (`16x16`) for each overlapping slot `s`. In `Mode::PLAY`, `table` and `matrices` are frozen for the entire epoch (~10,000+ batches). Pre-multiplying `T_fused[row, local_slot, d]` once when `set_network` loads new weights (~19 MB in bf16, <0.2 ms once per epoch) turns `k_patterns` into pure lookup-and-sum with zero matmuls. Today patterns + margin head add ~0.28 ms to a 3.59 ms 1,024-board `PLAY` batch, so the gain is modest (~3–5% on play), but worth keeping in mind if pattern widths or table sizes grow.

---

## Tier 3 — Algorithmic & architectural ideas to consider later

### 12. Muon optimizer with strided-batched Newton-Schulz (`src/algo.cu:895-1102`)

PufferLib replaced AdamW with **Muon** (Nesterov momentum + 5-step Newton-Schulz orthogonalization on 2D weights) and reports major sample-efficiency gains across RL benchmarks. Its CUDA implementation is notably clean:
- At init (`muon_init`), it groups consecutive equal-shape 2D parameter tensors into `MuonBatch` runs and runs all 5 Newton-Schulz steps in `bf16` via `cublasGemmStridedBatchedEx`.
- It stores only one `fp32` momentum buffer (`mb`) instead of AdamW's two (`mu` + `nu`), cutting optimizer VRAM by a third.

**Relevance to `turbozero`:** `12x128` has 12 identical blocks of `(128x256)` and `(256x128)` 1x1 conv matrices (plus `(128x8)` gates) that map naturally onto batched Newton-Schulz (grouping weights by shape across blocks). This is a **research experiment, not a drop-in speed win** — it interacts with `turbozero`'s high weight decay (`0.5`), norm-preserving EMA, and pattern tables/1D BN parameters (which would stay on AdamW). Worth testing in a dedicated Othello run once the baseline C++/CUDA run lands.

### 13. Cleanba 2-slot single-GPU async pipelining (`src/pufferl.cu:2063-2072, 3096-3123`)

PufferLib overlaps rollout collection (on high-priority CUDA streams via `cudaStreamCreateWithPriority`) with training the previous epoch (on a low-priority non-blocking `train_stream`) on a single GPU, accepting a 1-epoch policy lag.

**Where this does and does NOT help `turbozero`:**
- **Does NOT help `12x128` on one GPU:** As `cuda-learner-prototype`'s writeup already measured, `12x128` self-play keeps the GPU 90–98% busy and training saturates it too; running both on one RTX 5080 just split throughput in half.
- **DOES help CPU-solver-bound single-GPU runs:** On `4x64` with endgame solving, the GPU is 50–70% idle waiting on CPU solvers (e.g., 17,000 moves/s vs 58,000 without solving on H100). Running low-priority training steps behind high-priority self-play inference (accepting 1-epoch lag, which distributed mode already handles) would hide training almost completely behind CPU solve wait.

### 14. Multi-GPU data-parallel learner via `fork()` + `NCCL` inside CUDA graphs (`src/pufferl.cu:1553-1556, 3386-3460`)

Not needed today — self-play dominates cost (~85–95% of wall time) and a single H100 learner already keeps up with 9 L40S actors. If networks ever scale well beyond `12x128`, PufferLib's pattern (fork before any CUDA init, pass `ncclUniqueId` via pipe, capture `ncclAllReduce(..., ncclAvg)` directly inside the training CUDA graph, and keep child ranks alive until rank 0 finishes eval to avoid poisoning rank 0's CUDA graphs) is a clean minimal blueprint.

---

## What `turbozero` already matches or does better than PufferLib

So we don't chase optimizations already in place:

1. **CUDA graphs for both training and inference** (`core/gpu.h`, `core/search.cuh`) — including dynamic self-play batch sizes (top-eighth cached graphs, with sibling task `selfplay-fills-the-gpu` addressing partial-batch padding).
2. **L2-cache tiling + startup hardware auto-tuning** (`core/sizes.cuh`) — PufferLib has no equivalent to tiling activations for L2 residency or auto-tuning `--tile` / `--back-boards` / `--play-batch` per GPU.
3. **Deterministic fixed-point `int64` sparse scatter** (`games/othello/12x128/patterns.cuh`) — same core technique as PufferLib's `nmmo3`/`craftax`/`nethack`, just missing hot-row shared-memory aggregation (#4).
4. **CPU GEMM microkernel & unified CPU/GPU source** (`core/gemm.h`, `core/cpu.h`) — `turbozero`'s AVX-512/AVX2 register-blocked GEMM is far faster than PufferLib's naive 3-loop `src/puffercpu.c`.
5. **Float64 finite-difference gradient verification** (`core/checks.cuh`) — PufferLib only tests `bf16` vs `float32`, with no `float64` mode.
6. **Spin-waiting CPU thread pool + direct-mapped answer cache** (`core/search_threads.h`, `core/search_cache.h`) — avoids OpenMP wakeup latency and redundant GPU evaluations without breaking determinism.
7. **Fast incremental test builds** (`test.sh` using `-Ofc=min`/`-Ofc=mid`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, 4-way run parallelism) — already tuned for a `<5s` edit-test loop.

## What PufferLib does that does NOT fit `turbozero`

- **GPU-resident environments + full-horizon rollout graphs (`PUF_BACKEND == PUF_GPU`):** PufferLib captures `H` steps of `[policy + env_step]` into a single CUDA graph with zero CPU sync, which is how it hits millions of SPS on Breakout/Robot Arm. AlphaZero self-play requires MCTS (dynamic trees, PUCT, subtree reuse, answer cache, and deep CPU alpha-beta endgame solving), which is ill-suited to GPU warps — and `12x128` self-play already keeps the GPU 90–98% busy with CPU MCTS.
- **Skipping BatchNorm entirely:** PufferLib's MinGRU/MLP policies have no BatchNorm, letting them fuse and overwrite activations without batch-wide sync points. `turbozero`'s Othello and Connect Four networks rely on BatchNorm, which imposes real sync boundaries between tiles (`ready()`), limiting how aggressively activations can be collapsed in-place.
- **Single-slab `Allocator` replacing `device<T>()`:** PufferLib packs all params/grads/acts into 3 contiguous slabs (`src/pufferl.cu:218-262`). `turbozero` already packs all `weights` and `grads` into flat arrays (`Param::offset`), so a full Arena rewrite for activations isn't worth the churn except where specific scratch buffers alias (#9).
- **Skipping `cudaFree` / defensive checks (`SKILL_ISSUES.md`):** `turbozero` already keeps permanent allocations for the run's lifetime and uses `Scope` only for tests and `sizes.cuh`.
- **`Protein` GP hyperparameter sweeps (`src/protein.cu`):** Built for running 1,000+ fast multi-second Atari/Ocean runs on one multi-GPU box; `turbozero`'s long Othello runs are managed through Modal and armada/shipyard instead.

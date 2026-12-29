# Actor–Learner Distributed Wire Contract (v1)

This document defines the exact cross-repo boundary between:
- **`turbozero`** (Python/JAX GPU learner, fast GPU `-native.npz` exporter, Modal actor Python wrapper, local orchestrator)
- **`donnager`** (Rust; self-play in `src/selfplay/`, built as the C library `libdonnager_selfplay.so`, a game per thread)

Both repos test independently against mocked local directories using `LocalDirTransport`, and run on Modal over two **Modal Volumes v2** (`weights_vol` + `shards_vol`, zero egress).

---

## 1. Volume / Directory Layout

### `weights_vol` (1 writer: learner → N readers: actors)
```text
<run_id>/
  control.json                  # atomic temp+replace; version, pause/stop, search config
  weights/
    v000001-native.npz          # donnager/src/weights.h-compatible quantized int8/int16 net
    v000002-native.npz
    ...
  checkpoints/                  # saved states & avg checkpoints (learner-owned)
    avg4/
    state-100.npz
```
- Learner writes `weights/v<NNNNNN>-native.npz` via temp file + `os.replace`, then updates `control.json` via temp file + `os.replace`, closes all file handles, and calls `weights_vol.commit()`.
- Actors poll every ~15–20 s: ensure **zero open file handles** on `weights_vol`, call `weights_vol.reload()`, read `control.json`, and when `version` increases read `weights_path` into RAM, close it immediately, and pass the bytes/path to `sp_load_weights`.

### `shards_vol` (N writers: actors → 1 reader: learner)
```text
<run_id>/
  shards/
    <worker_id>/
      000001.tzs.zst            # immutable zstd-compressed game shard
      000002.tzs.zst
  workers/
    <worker_id>.json            # latest heartbeat/metrics written alongside each shard commit
  stop                          # optional external stop signal written by modal_dist.py stop
  override.json                 # optional cumulative LiveOverride written by modal_dist.py set
```
- Actors buffer completed games in local `/tmp` for ~10–20 s, write one immutable `.tzs.zst` file under `shards/<worker_id>/` + update `workers/<worker_id>.json`, close all handles, and call `shards_vol.commit()`.
- Learner's ingestion thread loops every ~3–5 s: ensures **zero open file handles** on `shards_vol`, calls `shards_vol.reload()`, reads unseen shard files into host RAM, closes handles, and bulk-splices into the GPU replay buffer. After saving a training state, learner deletes covered shards and calls `shards_vol.commit()`.
- `override.json` (v1) carries external hot-config overrides (`rev`, `lr`, `weight_decay`, `average_epochs`, `long_average_epochs`, `passes_per_position`, `num_epochs`, and self-play `SearchConfig` overrides like `sims`, `pcr_prob`, `pcr_fast_sims`, `move_temperature`, `sampling_moves`, `margin_tau`, `s8r12_starts`, `dirichlet_epsilon`, `micro_solve_empties`). The learner reads it during `shards_vol` polls, applies it cleanly at the next epoch boundary (zero XLA recompilation for optimizer/averager changes; immediate `control.json` publish + zero-restart actor engine swap for search changes), and saves the applied override in `state-<epoch>.npz`, so a learner restarted with its launch arguments goes on with it.

---

## 2. `control.json` Schema (v1)

```json
{
  "schema": 1,
  "run_id": "scan9x64-al-01",
  "version": 1,
  "weights_path": "weights/v000001-native.npz",
  "paused": false,
  "stop": false,
  "updated_at": 1797025800.0,
  "search": {
    "sims": 128,
    "pcr_prob": 1.0,
    "pcr_fast_sims": 0,
    "dirichlet_alpha": 0.3,
    "dirichlet_epsilon": 0.25,
    "sampling_moves": 20,
    "move_temperature": null,
    "forced_playouts": 0.0,
    "policy_target": "visits",
    "c_init": 1.25,
    "fpu": "-1",
    "root_fpu": null,
    "standard_starts": 0.0,
    "prior_temperature": 1.0,
    "solve_empties": 0,
    "solve_stop_high": 12,
    "solve_stop_low": 6,
    "solve_balance_parity": true,
    "solve_past_labels": "outcome",
    "solve_exact": false,
    "search_value": "wdl",
    "margin_tau": 8.0
  }
}
```
- `search` is a synchronous run's self-play (examples/othello/train.py's `add_selfplay_args`, which `modal_learner.py learn` takes as is; `modal_learner.search_config` maps them): `pcr_prob`/`pcr_fast_sims` are `--playout-cap P:FAST` (1.0/0 without), `move_temperature` is `--move-temperature` as `"EARLY:LATE:HALFLIFE:START"` or null, `policy_target` is `"visits"` or `"pruned-visits"`, `solve_empties` 0 is off.
- `version == 0` and `weights_path == null` means learner is initializing; actors wait until `version >= 1`.
- `paused == true` tells actors to call `sp_pause()` until `paused == false` (used by ratio control when shard backlog exceeds the cap).
- `stop == true` tells actors to drain remaining finished games, commit final shard, and exit cleanly.

---

## 3. `SelfplaySample` Struct & Shard Format (`.tzs.zst`)

Exact C / NumPy binary layout (**304 bytes**, 8-byte aligned, little-endian, zero implicit padding):

```c
struct SelfplaySample {
    uint64_t me_bits;        // offset   0 (8B): player-to-move discs (sq = r*8 + c, a1=0..h8=63)
    uint64_t opp_bits;       // offset   8 (8B): opponent discs
    uint64_t legal_squares;  // offset  16 (8B): legal square bitmask (bits 0..63)
    uint32_t visits[65];     // offset  24 (260B): MCTS visit counts per action 0..64 (64 = pass)
    float    root_q;         // offset 284 (4B): search root value for player to move, [-1, 1]
    uint32_t weight_version; // offset 288 (4B): weight version that evaluated this move
    uint32_t game_id;        // offset 292 (4B): worker-local monotonic game id
    uint8_t  legal_pass;     // offset 296 (1B): 1 if pass (action 64) is legal, else 0
    int8_t   outcome;        // offset 297 (1B): game result for player to move (-1, 0, +1)
    int8_t   margin;         // offset 298 (1B): final disc margin for player to move (-64..+64), or -128 (SP_MARGIN_UNKNOWN) for WDL-only solves
    uint8_t  cur_player;     // offset 299 (1B): 0 = Black, 1 = White
    uint8_t  ply;            // offset 300 (1B): 0-based ply within game
    uint8_t  _pad[3];        // offset 301 (3B): zero padding
};
static_assert(sizeof(SelfplaySample) == 304);
```

- **Final disc margin convention** (matches `examples/othello/game.py::scores`):
  `lead = my_discs - opp_discs; margin = lead + sign(lead) * (64 - my_discs - opp_discs)`.
- **Shard wire framing (`.tzs.zst`)**:
  1. 4-byte magic: `b"TZS1"`
  2. 4-byte unsigned little-endian `header_len`
  3. `header_len` bytes of UTF-8 JSON (`ShardMeta`: `schema`, `worker_id`, `seq`, `cpu_model`, `num_samples`, `num_games`, `num_moves`, `num_evals`, `num_solves`, `elapsed_s`, `created_at`)
  4. Zstd-compressed contiguous array of `num_samples` `SelfplaySample` structs (`num_samples * 304` uncompressed bytes)

---

## 4. `libdonnager_selfplay.so` C ABI

```c
#include <stdint.h>

typedef struct {
    int32_t  sims;              // full search MCTS iterations
    float    pcr_prob;          // probability of full search in (0, 1]; 1.0 disables PCR
    int32_t  pcr_fast_sims;     // fast search MCTS iterations (ignored if pcr_prob >= 1.0)
    float    dirichlet_alpha;   // Dirichlet concentration at full-search root
    float    dirichlet_epsilon; // Dirichlet noise weight at full-search root (0 disables)
    int32_t  sampling_moves;    // sample proportionally to visits for ply < sampling_moves (incl. opening)
    float    c_init;            // PUCT c_init (default 1.25)
    float    prior_temperature; // softmax temperature of network prior (default 1.0)
    float    fpu_value;         // FPU value (Q if !relative, reduction R if relative)
    int32_t  fpu_relative;      // 0 = fixed Q, 1 = parent - R * sqrt(visited_prior)
    float    root_fpu_value;    // root FPU value (used if has_root_fpu != 0)
    int32_t  root_fpu_relative;
    int32_t  has_root_fpu;      // 0 = use fpu_value/fpu_relative at root too
    float    standard_starts;   // fraction of games from standard Othello start (rest from XOT)
    uint64_t seed;              // base PRNG seed
    // Optional XOT openings: packed as num_openings pairs of (me_bits, opp_bits) + ply (uint8_t)
    const uint64_t* xot_me;
    const uint64_t* xot_opp;
    const uint8_t*  xot_ply;    // opening move count (e.g. 8 for XOT)
    int32_t  num_xot;
    int32_t  solve_empties;        // 0 disables actor-side solving; <= 32
    int32_t  solve_stop_high;      // stop_depths high (inclusive); 0 plays to terminal
    int32_t  solve_stop_low;       // stop_depths low (exclusive if < high; 0 <= low <= high)
    int32_t  solve_balance_parity; // non-zero: 50% defer solve point by 1 move
    int32_t  solve_past_labels;    // 0 = outcome, 1 = exact
    int32_t  solve_exact;          // 0 = WDL only (-128 margin), non-zero = exact margin
    int32_t  _pad_solve;
    float    move_temperature_early;    // with has_move_temperature: T at ply <= start
    float    move_temperature_late;     // T decays towards it
    float    move_temperature_halflife; // plies over which T's distance from late halves
    int32_t  move_temperature_start;    // ply T starts decaying from
    int32_t  has_move_temperature;      // non-zero: every move sampled from target^(1/T), replacing sampling_moves
    float    forced_playouts_k;         // KataGo forced playouts at full-search roots; 0 disables
    int32_t  policy_target;             // 0 = visits, 1 = pruned visits (KataGo policy target pruning)
    int32_t  _pad_targets;
    int32_t  search_value;              // 0 = WDL [-1, 1], 1 = expected disc margin [-64, 64]
    float    margin_tau;                // parent-centred margin PUCT scale in discs (> 0; 0 -> 8)
    float    s8r12_starts;              // share of non-standard games drawn on the fly from GGS s8r12 [0, 1]
    int32_t  micro_solve_empties;       // exact bitboard leaf solves in self-play MCTS at <= N empties (0..12; 0 disables)
} SelfplayConfig;  // 168 bytes; a new setting appends fields here

typedef struct {
    uint64_t evals;
    uint64_t moves;
    uint64_t games;
    uint64_t samples;
    uint64_t solves;
    uint32_t active_weight_version;
    uint32_t _pad;
} SelfplayStats;

// sizeof(SelfplayConfig): the actor refuses a library whose config differs from its own
uint32_t sp_config_size(void);
void*    sp_new(const SelfplayConfig* cfg);
void     sp_free(void* handle);
// Returns 0 on success, non-zero error code on invalid/corrupted file (never aborts).
int32_t  sp_load_weights(void* handle, const char* npz_path, uint32_t version);
int32_t  sp_start(void* handle, int32_t num_threads);
void     sp_pause(void* handle);
void     sp_resume(void* handle);
void     sp_stop(void* handle);
// Pops up to max_samples completed-game samples into `out`. Returns count written.
// Games are only pushed into the drain queue once finished (with outcome & margin filled).
int32_t  sp_drain_samples(void* handle, SelfplaySample* out, int32_t max_samples);
void     sp_stats(void* handle, SelfplayStats* out);
```

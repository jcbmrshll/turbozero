"""Strip the WDL/tanh `heads.value_linear` layer from a saved Trainer state `.npz`.

Allows branching a `value_head=wdl,score_head=margin` (or `value_head=tanh,score_head=margin`)
training run into a `value_head=none,score_head=margin` run without losing optimizer moments,
weight averages, replay buffer, active games, or search states.

Usage:
    uv run python examples/othello/strip_value_head.py \\
        --in /path/to/state-1250.npz \\
        --out /path/to/state-1250-novalue.npz
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import zstandard

from core.training.train import STATE_ZSTD_LEVEL, STATE_ZSTD_THREADS, SavedState


def _update_config(obj: Any) -> Any:
    """Rewrites `value_head=wdl`/`tanh` -> `value_head=none` in saved metadata."""
    if isinstance(obj, dict):
        return {
            k: (
                "none"
                if k == "value_head" and v in ("wdl", "tanh")
                else _update_config(v)
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_update_config(v) for v in obj]
    if isinstance(obj, str):
        return obj.replace("value_head=wdl", "value_head=none").replace(
            "value_head=tanh", "value_head=none"
        )
    return obj


def _is_value_linear_leaf(leaf_path: str) -> bool:
    return ".heads.value_linear." in leaf_path


def strip_value_head(src: str | Path, dst: str | Path) -> dict[str, int]:
    """Copy a saved Trainer state `.npz` to `dst` with all `heads.value_linear` leaves removed.

    Streams compressed `.npy.zst` bytes directly for unchanged entries (including the replay
    buffer), so converting a ~230 MB state takes under a second.

    Returns:
        mapping from state part name to number of leaves removed.
    """
    src_path = Path(src)
    dst_path = Path(dst)
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("output path must differ from input path")

    with SavedState(str(src_path)) as saved:
        meta = json.loads(str(saved["meta"]))

    if "leaves" not in meta:
        raise ValueError(f"{src_path} has no 'leaves' metadata")

    new_meta = json.loads(json.dumps(meta))
    if "config" in new_meta:
        new_meta["config"] = _update_config(new_meta["config"])

    removed: dict[str, int] = {}
    # part -> list of (old_idx, new_idx) for kept leaves
    remap: dict[str, list[tuple[int, int]]] = {}
    for part, leaves in meta["leaves"].items():
        kept_leaves = []
        pairs: list[tuple[int, int]] = []
        for old_i, leaf in enumerate(leaves):
            if _is_value_linear_leaf(leaf[0]):
                continue
            pairs.append((old_i, len(kept_leaves)))
            kept_leaves.append(leaf)
        n_removed = len(leaves) - len(kept_leaves)
        if n_removed:
            removed[part] = n_removed
        new_meta["leaves"][part] = kept_leaves
        remap[part] = pairs

    if not removed:
        raise ValueError(f"no heads.value_linear leaves found in {src_path}")

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")
    compressor = zstandard.ZstdCompressor(
        level=STATE_ZSTD_LEVEL, threads=STATE_ZSTD_THREADS
    )

    try:
        with (
            zipfile.ZipFile(src_path, "r") as zin,
            zipfile.ZipFile(tmp_path, "w", allowZip64=True) as zout,
        ):
            src_names = set(zin.namelist())
            ext = ".npy.zst" if "meta.npy.zst" in src_names else ".npy"

            # Write updated meta
            with (
                zout.open(f"meta{ext}", "w", force_zip64=True) as entry,
            ):
                meta_arr = np.asarray(json.dumps(new_meta))
                if ext == ".npy.zst":
                    with compressor.stream_writer(entry, closefd=False) as out:
                        np.lib.format.write_array(out, meta_arr, allow_pickle=False)
                else:
                    np.lib.format.write_array(entry, meta_arr, allow_pickle=False)

            # Copy non-part entries (e.g. key.npy.zst) verbatim
            part_prefixes = tuple(f"{p}." for p in meta["leaves"])
            for info in zin.infolist():
                if info.filename in ("meta.npy.zst", "meta.npy"):
                    continue
                if info.filename.startswith(part_prefixes):
                    continue
                with (
                    zin.open(info, "r") as fin,
                    zout.open(info.filename, "w", force_zip64=True) as fout,
                ):
                    while chunk := fin.read(1 << 20):
                        fout.write(chunk)

            # Copy kept part entries with re-indexed names
            for part, pairs in remap.items():
                for old_i, new_i in pairs:
                    old_name = f"{part}.{old_i}{ext}"
                    new_name = f"{part}.{new_i}{ext}"
                    with (
                        zin.open(old_name, "r") as fin,
                        zout.open(new_name, "w", force_zip64=True) as fout,
                    ):
                        while chunk := fin.read(1 << 20):
                            fout.write(chunk)

        os.replace(tmp_path, dst_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return removed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Strip heads.value_linear from a saved Trainer state .npz"
    )
    parser.add_argument("--in", dest="src", type=Path, required=True)
    parser.add_argument("--out", dest="dst", type=Path, required=True)
    args = parser.parse_args()
    removed = strip_value_head(args.src, args.dst)
    summary = ", ".join(f"{k}: -{v}" for k, v in removed.items())
    print(f"wrote {args.dst} (removed {summary})")


if __name__ == "__main__":
    main()

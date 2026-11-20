#!/usr/bin/env python
"""
Per-trench FISH QC: for each v5 trench, extract FISH signal at the
registered FISH coordinates and compute summary metrics.

Goal: validate the live↔FISH registration AND drop trenches that won't
decode (no FISH signal) BEFORE committing them to GPU segmentation.

Per-FOV worker:
  1. List FISH HDF5 files for this FOV; figure out which fluorescent
     channels are present (Cy5, Cy7, and one of GFP or RFP). Find n_rounds.
  2. For each trench at (x_centre_fov, mother_y_in_fov) in v5 metadata,
     compute its FISH coordinate via the per-FOV (live_to_fish_dy, dx).
  3. Per bit (channel × round), extract the 99th-percentile pixel inside
     the trench window in that FISH HDF5 image.
  4. Background = 20th-percentile of same window in all bits (per trench).
  5. Bit is "above" if 99 > max(bg*1.5, bg+5).
  6. Per trench: fish_max_signal, fish_mean_signal_across_bits,
     fish_n_bits_above, fish_top1_pct (highest of the 30 percentiles).

Output: <kymograph>/fish_qc.parquet

Joint analysis (separate pass) reports the cross-table of
pheno-occupancy × FISH-occupancy.
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FILE_RX = re.compile(
    r"fov=(?P<fov>\d+)_config=(?P<ch>[^_]+)_t=(?P<t>\d+)\.hdf5$")
# Marlin convention: GFP-or-RFP first, then Cy5, then Cy7
# (channel-major bit ordering)
CHANNEL_ORDER = ["GFP", "RFP", "Cy5", "Cy7"]


def list_fish_files_for_fov(fish_dir: str, fov: int):
    """Returns dict[(channel, round_int)] = path."""
    out = {}
    for p in glob.glob(os.path.join(fish_dir, f"fov={fov}_*.hdf5")):
        m = FILE_RX.search(p)
        if not m:
            continue
        if int(m["fov"]) != fov:
            continue
        out[(m["ch"], int(m["t"]))] = p
    return out


def trench_box_99(frame: np.ndarray, fish_y: int, fish_x: int,
                  half_y: int, half_x: int,
                  quantile: float = 0.99) -> tuple[float, float]:
    """99th + 20th percentile of pixels in the FISH trench window.
    Returns (NaN, NaN) if the window falls fully outside the image."""
    H, W = frame.shape
    y_lo = max(0, fish_y - half_y); y_hi = min(H, fish_y + half_y)
    x_lo = max(0, fish_x - half_x); x_hi = min(W, fish_x + half_x)
    if y_hi <= y_lo or x_hi <= x_lo:
        return float("nan"), float("nan")
    patch = frame[y_lo:y_hi, x_lo:x_hi]
    return float(np.quantile(patch, quantile)), float(np.quantile(patch, 0.2))


def per_fov_fish_qc(payload: dict) -> dict:
    cfg = payload["cfg"]
    fov = payload["fov"]
    meta = payload["meta"]   # already filtered to this FOV
    fish_dir = cfg["fish_dir"]
    half_y = cfg["half_y"]
    half_x = cfg["half_x"]
    quantile = cfg["quantile"]
    t0 = time.time()
    files = list_fish_files_for_fov(fish_dir, fov)
    if not files:
        return dict(fov=fov, status="no_fish_files", df=None,
                    elapsed=time.time() - t0)

    # Determine present fluorescent channels and n_rounds
    channels_present = sorted({ch for (ch, t) in files.keys()
                                if ch in CHANNEL_ORDER})
    rounds_present = sorted({t for (ch, t) in files.keys()
                              if ch in CHANNEL_ORDER})
    if not channels_present or not rounds_present:
        return dict(fov=fov, status="no_fluor_channels", df=None,
                    elapsed=time.time() - t0)

    # Per-FOV shift: live → FISH (NaN if registration failed)
    dy = float(meta["live_to_fish_dy"].iloc[0])
    dx = float(meta["live_to_fish_dx"].iloc[0])
    if np.isnan(dy) or np.isnan(dx):
        dy = dx = 0.0
    # The live trench crop is ASYMMETRIC: it extends `trench_len_y` toward
    # the open end and `back_margin` past the mother. So the trench's true
    # center in image-y is offset from `mother_y_in_fov` by either
    # +(trench_len_y - back_margin)/2 (mother_side='low') or
    # -(trench_len_y - back_margin)/2 (mother_side='high').
    # Without that offset, a symmetric FISH window would span BOTH sub-rows
    # of a pair and pick up the partner's cells.
    TLY = cfg.get("trench_len_y", 180)
    BM = cfg.get("back_margin", 10)
    offset = (TLY - BM) / 2.0
    side = meta["mother_side"].fillna("").to_numpy()
    y_offset = np.where(side == "low", +offset,
              np.where(side == "high", -offset, 0.0))
    fish_y = (meta["mother_y_in_fov"].to_numpy() + dy
              + y_offset).round().astype(int)
    fish_x = (meta["x_centre_fov"].to_numpy() + dx).round().astype(int)

    n_trench = len(meta)
    bit_cols = []
    sig_arr = np.full((n_trench, len(channels_present), len(rounds_present)),
                      np.nan, dtype=np.float32)
    bg_arr = np.full_like(sig_arr, np.nan)

    for ci, ch in enumerate(channels_present):
        for ti, t in enumerate(rounds_present):
            p = files.get((ch, t))
            if p is None:
                continue
            with h5py.File(p, "r") as h:
                frame = h["data"][:]
            for i in range(n_trench):
                sig, bg = trench_box_99(frame, fish_y[i], fish_x[i],
                                         half_y, half_x, quantile)
                sig_arr[i, ci, ti] = sig
                bg_arr[i, ci, ti] = bg
            bit_cols.append(f"{ch}_t{t}")

    # Per-trench summary
    # Bit-above test: 99 > max(bg * 1.5, bg + 5)
    bg_thr = np.maximum(bg_arr * 1.5, bg_arr + 5.0)
    above = sig_arr > bg_thr  # (n, ch, t)
    sig_flat = sig_arr.reshape(n_trench, -1)
    above_flat = above.reshape(n_trench, -1)

    df = pd.DataFrame({
        "file_idx":           meta["file_idx"].to_numpy(),
        "file_trench_idx":    meta["file_trench_idx"].to_numpy(),
        "fov":                fov,
        "fish_y":             fish_y,
        "fish_x":             fish_x,
        "live_to_fish_dy":    dy,
        "live_to_fish_dx":    dx,
        "fish_n_bits":        sig_flat.shape[1],
        "fish_max_signal":    np.nanmax(sig_flat, axis=1).astype(np.float32),
        "fish_mean_signal":   np.nanmean(sig_flat, axis=1).astype(np.float32),
        "fish_n_bits_above":  above_flat.sum(axis=1).astype(np.int32),
        "fish_frac_bits_above": (above_flat.sum(axis=1) /
                                  above_flat.shape[1]).astype(np.float32),
        "fish_channels":      ",".join(channels_present),
        "fish_rounds":        len(rounds_present),
    })
    return dict(fov=fov, status="ok", df=df,
                elapsed=time.time() - t0,
                n_trench=n_trench, n_bits=sig_flat.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", required=True,
                    help="v5 metadata.parquet path")
    ap.add_argument("--fish-dir", required=True)
    ap.add_argument("--out", required=True,
                    help="output parquet path")
    ap.add_argument("--half-y", type=int, default=95,
                    help="half-height of FISH trench window (default 95 — "
                    "matches v5 trench_len_y/2)")
    ap.add_argument("--half-x", type=int, default=6,
                    help="half-width of FISH trench window (default 6 — "
                    "matches v5 trench_width_x/2)")
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--fovs", default="all",
                    help="comma-separated FOV ids or 'all'")
    args = ap.parse_args()

    print(f"[fish_qc] loading {args.metadata} ...", flush=True)
    meta_all = pd.read_parquet(args.metadata)
    print(f"[fish_qc] {len(meta_all):,} trenches across "
          f"{meta_all['fov'].nunique():,} FOVs", flush=True)

    if args.fovs == "all":
        fov_list = sorted(meta_all["fov"].unique().tolist())
    else:
        fov_list = [int(x) for x in args.fovs.split(",")]
    print(f"[fish_qc] processing {len(fov_list):,} FOVs with "
          f"workers={args.workers}", flush=True)

    cfg = dict(fish_dir=args.fish_dir, half_y=args.half_y,
               half_x=args.half_x, quantile=args.quantile,
               trench_len_y=180, back_margin=10)
    payloads = []
    for fov in fov_list:
        m = meta_all[meta_all["fov"] == fov]
        if len(m) == 0:
            continue
        payloads.append(dict(cfg=cfg, fov=fov, meta=m))

    t0 = time.time(); done = 0
    parts = []
    if args.workers == 1:
        for p in payloads:
            r = per_fov_fish_qc(p)
            done += 1
            if r["df"] is not None:
                parts.append(r["df"])
            if done % 50 == 0 or done == len(payloads):
                print(f"[fish_qc] {done:,}/{len(payloads):,}  "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(per_fov_fish_qc, p): p for p in payloads}
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                if r["df"] is not None:
                    parts.append(r["df"])
                if done % 50 == 0 or done == len(payloads):
                    print(f"[fish_qc] {done:,}/{len(payloads):,}  "
                          f"elapsed={time.time()-t0:.0f}s  "
                          f"parts={len(parts)}", flush=True)
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(args.out, index=False)
    print(f"\n[fish_qc] wrote {args.out}  ({len(df):,} trenches)", flush=True)
    print(f"[fish_qc] fish_n_bits_above: "
          f"median={df['fish_n_bits_above'].median():.0f}  "
          f"p90={df['fish_n_bits_above'].quantile(0.9):.0f}  "
          f"max={df['fish_n_bits_above'].max()}")
    print(f"[fish_qc] fish_max_signal:   "
          f"median={df['fish_max_signal'].median():.0f}  "
          f"p90={df['fish_max_signal'].quantile(0.9):.0f}")


if __name__ == "__main__":
    main()

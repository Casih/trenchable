#!/usr/bin/env python
"""
Raw-intensity per-trench QC computed directly from kymograph_*.hdf5.

No segmentation required. Quantifies the extraction failure modes:
  - emptied before FISH-time (last5_maxP proxy)
  - split between two adjacent trenches (bimodality + edge_dominant)
  - two trenches merged into one crop (n_peaks_above_06, x_centroid_std)

Output: artifacts/<dataset>/kymograph/extraction_qc.parquet with columns
  file_idx, file_trench_idx,
  maxP, last5_maxP,
  x_centroid_std, bimodality, n_peaks_above_06, edge_dominant_x,
  single_column_score
plus a 4-panel histogram PNG.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def per_file_qc(args):
    # v3: induction_frame carried in so the occupancy gate can use the pre induction window
    file_path, channel, last_window, induction_frame = args
    rows = []
    with h5py.File(file_path, "r") as h:
        if channel not in h:
            return pd.DataFrame()
        dset = h[channel]
        n, T, H, W = dset.shape
        file_idx = int(os.path.basename(file_path)
                       [len("kymograph_"):-len(".hdf5")])
        # read the whole channel as uint16 (compressed on disk; uncompressed
        # memory ≈ n*T*H*W*2 ≈ 580 MB / FOV for n=1500). OK on this box.
        arr = dset[:, :, :, :].astype(np.uint16)
    # Per-trench background: 20th percentile across all pixels.
    bg = np.quantile(arr.reshape(n, -1), 0.2, axis=1)              # (n,)
    thr = np.maximum(bg * 1.5, bg + 5.0)                            # (n,)
    bright = arr > thr[:, None, None, None]                         # (n,T,H,W)

    # maxP across full T window (existing metric for reference).
    row_max = bright.max(axis=3)                                    # (n,T,H)
    persistence_t = row_max.mean(axis=2)                            # (n,T)
    maxP = persistence_t.max(axis=1)                                # (n,)

    # last-N maxP: proxy for "cells present at FISH time"
    last5_maxP = persistence_t[:, -last_window:].max(axis=1)        # (n,)

    # v3 addition, priority 1.1. last5_maxP asks whether the trench still held bright pixels in the
    # FINAL frames of the movie, which is AFTER induction. Any peptide that lyses its cells, clears
    # the trench, or compacts and loses them fails it and is dropped before segmentation, so the
    # screen stopped looking at exactly the phenotypes it is for. pre_maxP asks the phenotype free
    # question instead: was the trench well occupied BEFORE induction? Occupancy is read as the
    # best run of 5 consecutive pre induction frames, so one dim frame does not sink a good trench.
    pre_t = persistence_t[:, :induction_frame]
    if pre_t.shape[1] >= last_window:
        _w = np.lib.stride_tricks.sliding_window_view(pre_t, last_window, axis=1)
        pre_maxP = _w.min(axis=2).max(axis=1)        # best 5 consecutive frames, by their weakest
    else:
        pre_maxP = pre_t.max(axis=1) if pre_t.shape[1] else np.zeros(len(persistence_t), np.float32)
    pre_p75 = np.percentile(pre_t, 75, axis=1) if pre_t.shape[1] else np.zeros(len(persistence_t), np.float32)

    # Mean x-profile across time (frame-averaged intensity per column).
    xprof = arr.mean(axis=(1, 2)).astype(np.float32)                # (n, W)
    # Normalise per trench so peaks/troughs are comparable.
    xprof_n = xprof - xprof.min(axis=1, keepdims=True)
    xprof_max = xprof.max(axis=1, keepdims=True) - xprof.min(axis=1, keepdims=True)
    xprof_n = xprof_n / (xprof_max + 1e-6)                          # (n, W)

    # x-centroid std of bright pixels (across time).
    x_grid = np.arange(W).reshape(1, 1, 1, W)
    weight = bright.astype(np.float32)
    wsum = weight.sum(axis=(2, 3))                                  # (n,T)
    xc = (weight * x_grid).sum(axis=(2, 3)) / (wsum + 1e-6)         # (n,T)
    valid = wsum >= 5
    x_centroid_std = np.zeros(n, dtype=np.float32)
    for i in range(n):
        v = xc[i, valid[i]]
        x_centroid_std[i] = float(np.std(v)) if v.size > 1 else 0.0

    # Bimodality: peak at BOTH left third AND right third, dim middle.
    third = max(W // 3, 1)
    left_peak = xprof_n[:, :third].max(axis=1)
    right_peak = xprof_n[:, -third:].max(axis=1)
    middle_peak = (xprof_n[:, third:-third].max(axis=1)
                   if W >= 6 else np.zeros(n))
    bimodality = np.minimum(left_peak, right_peak) - middle_peak    # (n,)

    # Count peaks above 0.6.
    above = (xprof_n > 0.6).astype(int)
    # Edge-detect transitions on each row.
    pad = np.zeros((n, 1), dtype=int)
    above_pad = np.concatenate([pad, above, pad], axis=1)
    diff = np.diff(above_pad, axis=1)
    n_peaks_above_06 = (diff == 1).sum(axis=1).astype(np.int32)

    # argmax position relative to edges.
    argmax_x = xprof_n.argmax(axis=1)
    edge_dominant = ((argmax_x <= 2) | (argmax_x >= W - 3)).astype(np.int32)

    # Single-column score: high when one dominant peak away from edges.
    single_column_score = (
        (n_peaks_above_06 == 1).astype(np.float32) *
        (1.0 - edge_dominant) *
        (1.0 - np.clip(np.maximum(bimodality, 0.0), 0, 1))
    )

    return pd.DataFrame({
        "file_idx": np.full(n, file_idx, dtype=np.int64),
        "file_trench_idx": np.arange(n, dtype=np.int64),
        "maxP": maxP.astype(np.float32),
        "last5_maxP": last5_maxP.astype(np.float32),
        "pre_maxP": pre_maxP.astype(np.float32),        # v3, priority 1.1
        "pre_p75": pre_p75.astype(np.float32),          # v3, priority 1.1
        "x_centroid_std": x_centroid_std,
        "bimodality": bimodality.astype(np.float32),
        "n_peaks_above_06": n_peaks_above_06,
        "edge_dominant": edge_dominant,
        "single_column_score": single_column_score,
        "argmax_x": argmax_x.astype(np.int32),
    })


def plot_distributions(df: pd.DataFrame, out_path: str):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    ax = axes[0, 0]
    ax.hist(df["last5_maxP"], bins=40, range=(0, 1), color="#c87a4f")
    ax.axvline(0.5, ls="--", c="k", lw=0.8)
    ax.set_xlabel("last5_maxP (cells present at end of 60-frame clip)")
    ax.set_ylabel("trenches"); ax.set_title("last-5-frame persistence")

    ax = axes[0, 1]
    ax.hist(df["bimodality"], bins=40, color="#5da162")
    ax.axvline(0.2, ls="--", c="k", lw=0.8)
    ax.set_xlabel("bimodality (left+right peaks - middle peak)")
    ax.set_ylabel("trenches"); ax.set_title("split-between detector  ( > 0.2 = bad )")

    ax = axes[0, 2]
    ax.hist(df["n_peaks_above_06"], bins=range(0, 6), color="#3a78b8")
    ax.set_xlabel("n_peaks_above_0.6 in mean x-profile")
    ax.set_ylabel("trenches"); ax.set_title("double-column detector  ( ≥ 2 = bad )")

    ax = axes[1, 0]
    counts = df["edge_dominant"].value_counts()
    ax.bar(["center-dominant", "edge-dominant"],
           [counts.get(0, 0), counts.get(1, 0)],
           color=["#5da162", "#c44"])
    ax.set_ylabel("trenches")
    ax.set_title("edge_dominant  (argmax within 2 px of left/right edge = bad)")

    ax = axes[1, 1]
    ax.hist(df["x_centroid_std"], bins=40, color="#9a6dbb")
    ax.axvline(2.0, ls="--", c="k", lw=0.8)
    ax.set_xlabel("x_centroid_std (bright-pixel x scatter over time)")
    ax.set_ylabel("trenches"); ax.set_title("x-scatter  ( > 2 px = suspicious )")

    ax = axes[1, 2]
    # composite: keep = passes ALL gates
    keep = (
        (df["last5_maxP"] >= 0.5) &
        (df["bimodality"] < 0.2) &
        (df["n_peaks_above_06"] == 1) &
        (df["edge_dominant"] == 0) &
        (df["x_centroid_std"] < 2.0)
    )
    breakdown = pd.Series({
        "all trenches": len(df),
        "pass last5_maxP ≥0.5": int((df["last5_maxP"] >= 0.5).sum()),
        "pass bimodality <0.2": int((df["bimodality"] < 0.2).sum()),
        "pass n_peaks ==1": int((df["n_peaks_above_06"] == 1).sum()),
        "pass not edge_dom": int((df["edge_dominant"] == 0).sum()),
        "pass x_std <2": int((df["x_centroid_std"] < 2.0).sum()),
        "ALL gates": int(keep.sum()),
    })
    ax.barh(breakdown.index, breakdown.values, color="#3a78b8")
    for i, v in enumerate(breakdown.values):
        ax.text(v, i, f"  {v:,} ({100*v/len(df):.0f}%)",
                va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("trenches passing")
    ax.set_title("filter breakdown")

    fig.suptitle("Extraction QC distributions (raw-intensity, no segmentation)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kymograph-dir", required=True)
    ap.add_argument("--channel", default="mCherry")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--last-window", type=int, default=5,
                    help="number of last frames for last5_maxP")
    ap.add_argument("--induction-frame", type=int, default=24, dest="induction_frame",
                    help="v3: frames before this are the pre induction occupancy window")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(args.kymograph_dir,
                                            "kymograph_*.hdf5")))
    print(f"[xqc] {len(files):,} kymograph files in {args.kymograph_dir}",
          flush=True)
    print(f"[xqc] running {args.workers} workers", flush=True)
    t0 = time.time()
    payloads = [(f, args.channel, args.last_window, args.induction_frame) for f in files]
    dfs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(per_file_qc, p): p for p in payloads}
        for k, fut in enumerate(as_completed(futs), 1):
            try:
                dfs.append(fut.result())
            except Exception as exc:
                print(f"[xqc] FOV failed: {type(exc).__name__}: {exc}",
                      flush=True)
            if k % 50 == 0 or k == len(files):
                print(f"[xqc] {k:,}/{len(files):,}  "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)
    df = pd.concat(dfs, ignore_index=True)
    pq_out = os.path.join(args.out_dir, "extraction_qc.parquet")
    df.to_parquet(pq_out, index=False)
    print(f"[xqc] wrote {pq_out}  ({len(df):,} trenches)", flush=True)

    png_out = os.path.join(args.out_dir, "extraction_qc_distributions.png")
    plot_distributions(df, png_out)
    print(f"[xqc] wrote {png_out}", flush=True)

    # summary
    keep = (
        (df["last5_maxP"] >= 0.5) &
        (df["bimodality"] < 0.2) &
        (df["n_peaks_above_06"] == 1) &
        (df["edge_dominant"] == 0) &
        (df["x_centroid_std"] < 2.0)
    )
    print(f"\n[xqc] SUMMARY across {len(df):,} trenches:")
    print(f"  fraction passing last5_maxP ≥0.5: "
          f"{100*(df['last5_maxP']>=0.5).mean():.1f}%")
    print(f"  fraction passing bimodality <0.2: "
          f"{100*(df['bimodality']<0.2).mean():.1f}%")
    print(f"  fraction passing n_peaks ==1:     "
          f"{100*(df['n_peaks_above_06']==1).mean():.1f}%")
    print(f"  fraction passing edge not dom:    "
          f"{100*(df['edge_dominant']==0).mean():.1f}%")
    print(f"  fraction passing x_std <2:        "
          f"{100*(df['x_centroid_std']<2.0).mean():.1f}%")
    print(f"  fraction passing ALL gates:       "
          f"{100*keep.mean():.1f}%  ({int(keep.sum()):,} trenches)")


if __name__ == "__main__":
    main()

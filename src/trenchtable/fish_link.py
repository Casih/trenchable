#!/usr/bin/env python
"""Link live-cell trenches to FISH signal + codebook identity.

Steps (per FOV):
  1. Read live-cell trench metadata (x_global, y_global per trench).
  2. Apply registration shift to predict FISH coordinates.
  3. For each (predicted_y, predicted_x), crop FISH at every (channel, round)
     and compute mean intensity within the trench window.
  4. Per (channel, round), normalise the per-trench signals (subtract
     per-channel-per-round background = global low quantile; divide by
     per-channel-per-round MAD).  Each trench gets a 0/1 bit per (ch, round)
     by thresholding the normalised signal at `bit_thresh`.
  5. Concatenate bits in user-specified order (default: round 1 Cy5, Cy7,
     GFP, round 2 Cy5, ...) → observed 30-bit barcode per trench.
  6. Look up the observed barcode in the codebook (best Hamming match,
     ties broken by lowest barcodeid).

Outputs:
  <out>/linked_fov{N}.parquet — one row per live trench, with
  file_idx, file_trench_idx, y_global, x_global, predicted_fish_y,
  predicted_fish_x, observed_barcode, hamming_to_best, best_barcodeid,
  best_match_id, parent_gene_s, category, plus all 30 raw intensities.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

from .fish_extract import list_fish_files, load_fish_frame  # noqa: E402


def crop_stat(frame: np.ndarray, yc: int, xc: int,
              half_y: int, half_x: int,
              quantile: float = 0.99) -> float:
    """Return a high quantile of pixels inside the crop window.  Using a high
    quantile rather than the mean makes the signal robust to (a) sparse
    in-trench signal (only a few pixels lit by the probe), and (b) cells
    that were lost in some rounds — if there are no bright pixels, the
    quantile sits at the background level."""
    H, W = frame.shape
    y_lo = max(0, yc - half_y); y_hi = min(H, yc + half_y)
    x_lo = max(0, xc - half_x); x_hi = min(W, xc + half_x)
    if y_hi <= y_lo or x_hi <= x_lo:
        return np.nan
    return float(np.quantile(frame[y_lo:y_hi, x_lo:x_hi], quantile))


def extract_signals(fish_dir: str, fov: int, channels: list[str],
                    live_meta: pd.DataFrame, dy: float, dx: float,
                    half_y: int, half_x: int,
                    quantile: float = 0.99) -> pd.DataFrame:
    """Returns a wide DataFrame: one row per trench, columns for each
    (channel, round) high-quantile intensity in the crop window."""
    files = list_fish_files(fish_dir, fov)
    rounds = sorted({t for (ch, t) in files if ch in channels})
    out = live_meta[["file_idx", "file_trench_idx", "y_global", "x_global"]].copy()
    out["fish_y"] = (out["y_global"] - dy).round().astype(int)
    out["fish_x"] = (out["x_global"] - dx).round().astype(int)
    for ch in channels:
        for t in rounds:
            path = files.get((ch, t))
            if path is None:
                out[f"{ch}_t{t}"] = np.nan
                continue
            frame = load_fish_frame(path)
            vals = np.array([crop_stat(frame, int(yc), int(xc), half_y, half_x,
                                       quantile)
                             for yc, xc in zip(out["fish_y"], out["fish_x"])])
            out[f"{ch}_t{t}"] = vals
    return out


def bits_from_signals(sig_df: pd.DataFrame, channels: list[str],
                      n_rounds: int, bit_thresh: float = 1.0,
                      block_grid: int = 1, min_per_block: int = 120,
                      frame_h: float = 2304.0, frame_w: float = 4096.0
                      ) -> tuple[np.ndarray, list[str]]:
    """Marlin-convention bit extraction.

    Returns
        bits  : (n_trenches, 30) uint8 array IN FISH ORDER (channel-major):
                [ch1_t1..ch1_tN, ch2_t1..ch2_tN, ch3_t1..ch3_tN] where
                channels is given in the marlin order (GFP or RFP first,
                then Cy5, then Cy7).
        order : list of column names in the same order as the bits columns.

    Threshold per (channel, round) via 2-component Gaussian mixture on the
    per-bit-median-normalised signal — robust to per-channel autofluorescence
    differences.

    v3, 2026-11-17. `block_grid` sets how local the reference population is. The threshold for a
    bit is estimated from other trenches at that same bit, which is the right comparison because
    the measurement is the brightest pixel in the trench, so the question is "is there a spot
    here", not "is this trench bright". What was wrong in v2 is only how far that comparison
    reaches: one threshold spanned a whole field of view whose illumination is not uniform.
    block_grid=g splits the frame into g x g blocks and fits the mixture inside each, falling back
    to the whole frame for a block holding fewer than min_per_block trenches, since below about 70
    the two-component fit degrades and does worse than no localisation at all.

    Measured on 8 fields of one chip, 11,668 trenches, scored by the fraction of called barcodes
    within hamming 1 of a real codeword (chance 0.35%): whole field 46.12%, 2x2 48.29%, 3x3 49.99%,
    4x4 50.40%, 5x5 49.61%, 6x6 48.21%, 8x8 45.79%. With the flat field applied first, 2x2 is best
    at 51.33% against 47.34% for the flat-fielded whole field, so the production setting is the
    flat field plus block_grid=2.

    block_grid=1 reproduces the v2 call exactly and is the default, so this parameter never changes
    a result unless a caller asks for it. Needs `fish_y` and `fish_x` in sig_df when block_grid > 1.
    """
    from sklearn.mixture import GaussianMixture
    order = []
    n_trenches = len(sig_df)
    bits = np.zeros((n_trenches, len(channels) * n_rounds), dtype=np.uint8)

    if block_grid > 1:
        if not {"fish_y", "fish_x"} <= set(sig_df.columns):
            raise KeyError("block_grid > 1 needs fish_y and fish_x in sig_df")
        gi = np.clip((sig_df["fish_y"].to_numpy(float) / frame_h * block_grid).astype(int),
                     0, block_grid - 1)
        gj = np.clip((sig_df["fish_x"].to_numpy(float) / frame_w * block_grid).astype(int),
                     0, block_grid - 1)
        block = gi * block_grid + gj
        allrows = np.arange(n_trenches)
        groups = []                      # (rows to write, rows to fit the mixture on)
        for b in np.unique(block):
            idx = np.flatnonzero(block == b)
            # a block holding too few trenches cannot support a two-component fit, so those rows
            # are still written but the threshold comes from the whole frame
            groups.append((idx, idx if len(idx) >= min_per_block else allrows))
    else:
        allrows = np.arange(n_trenches)
        groups = [(allrows, allrows)]

    bit_idx = 0
    for ch in channels:
        for t in range(1, n_rounds + 1):
            col = f"{ch}_t{t}"
            order.append(col)
            vals = sig_df[col].to_numpy(dtype=np.float64)
            for write_idx, fit_idx in groups:
                ref = vals[fit_idx]
                med = np.median(ref) + 0.1
                gmm = GaussianMixture(n_components=2, n_init=3,
                                       random_state=0).fit((ref / med).reshape(-1, 1))
                lo_idx = int(np.argmin(gmm.means_))
                assign = gmm.predict((vals[write_idx] / med).reshape(-1, 1))
                if lo_idx == 1:
                    assign = 1 - assign
                bits[write_idx, bit_idx] = assign.astype(np.uint8)
            bit_idx += 1
    return bits, order


# Codebook bit index per FISH measurement position.  From trenchripper marlin.py:
#   barcode_to_FISH(cycleorder=[...]) — FISH_bit[i] = codebook_bit[cycleorder[i]]
# Order: GFP/RFP rounds 1-10, Cy5 rounds 1-10, Cy7 rounds 1-10.
MARLIN_CYCLEORDER = np.array([0, 1, 6, 7, 12, 13, 18, 19, 24, 25,
                               2, 3, 8, 9, 14, 15, 20, 21, 26, 27,
                               4, 5, 10, 11, 16, 17, 22, 23, 28, 29],
                              dtype=np.int32)


def encode_barcode(bits_row: np.ndarray) -> str:
    return "".join(str(b) for b in bits_row)


def load_codebook(tsv_path: str, only_categories: list[str] | None = None
                  ) -> pd.DataFrame:
    df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    df = df[df["barcode"].notna()].copy()
    if only_categories:
        df = df[df["category"].isin(only_categories)]
    keep_cols = ["barcodeid", "barcode", "best_match_id",
                 "parent_gene(s)", "category", "Annotation_NC000913.3",
                 "Localization"]
    keep_cols = [c for c in keep_cols if c in df.columns]
    return df[keep_cols].reset_index(drop=True)


def best_match(observed: str, codebook: pd.DataFrame
               ) -> tuple[int, int, dict]:
    """Returns (codebook_index, hamming_distance, codebook_row_dict)."""
    cb = codebook["barcode"].to_numpy()
    # vectorised hamming distance
    obs = np.frombuffer(observed.encode(), dtype=np.uint8)
    distances = np.zeros(len(cb), dtype=np.int32)
    for i, bc in enumerate(cb):
        bc_arr = np.frombuffer(bc.encode(), dtype=np.uint8)
        distances[i] = int((obs != bc_arr).sum())
    j = int(np.argmin(distances))
    return j, int(distances[j]), codebook.iloc[j].to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-meta-parquet", required=True,
                    help="live-cell kymograph metadata.parquet")
    ap.add_argument("--maxP-parquet", default=None,
                    help="optional maxP filter — only link trenches that pass")
    ap.add_argument("--maxP-threshold", type=float, default=0.5)
    ap.add_argument("--registration-json", required=True)
    ap.add_argument("--fish-dir", required=True)
    ap.add_argument("--codebook-tsv", required=True)
    ap.add_argument("--fov", type=int, required=True)
    ap.add_argument("--channels", default="GFP,Cy5,Cy7",
                    help="Channel order MUST match marlin convention: "
                    "[RFP or GFP], Cy5, Cy7.  This experiment is GFP, so "
                    "the default GFP,Cy5,Cy7 is correct.  Use RFP,Cy5,Cy7 "
                    "for RFP-based experiments.")
    ap.add_argument("--n-rounds", type=int, default=10)
    ap.add_argument("--half-y", type=int, default=30,
                    help="half-height of FISH crop (px). The mother lives "
                    "near the closed end so we don't need the full 150-px "
                    "Y-span — 30 captures the upper portion where the "
                    "mother sits (after standardised orientation).")
    ap.add_argument("--half-x", type=int, default=5,
                    help="half-width of FISH crop (px). Chip is 15-px "
                    "spacing, trench is ~10 px wide — half-x=5 keeps us "
                    "inside the trench.")
    ap.add_argument("--bit-thresh", type=float, default=1.0,
                    help="MAD-normalised score threshold for 0/1 bit.")
    ap.add_argument("--quantile", type=float, default=0.99,
                    help="Quantile of crop pixels used as the trench signal "
                    "(robust to sparse signal / cell loss between rounds).")
    ap.add_argument("--codebook-categories", default=None,
                    help="comma-separated category filter on the codebook")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    channels = args.channels.split(",")

    t0 = time.time()
    # 1. live metadata
    live = pd.read_parquet(args.live_meta_parquet)
    live = live[live.fov == args.fov].reset_index(drop=True)
    print(f"[link] live trenches for FOV {args.fov}: {len(live)}")
    if args.maxP_parquet:
        mp = pd.read_parquet(args.maxP_parquet)
        live = live.merge(mp, on=["file_idx", "file_trench_idx"], how="left")
        before = len(live)
        live = live[live["maxP"] >= args.maxP_threshold].reset_index(drop=True)
        print(f"[link] maxP>={args.maxP_threshold} filter: "
              f"{before} -> {len(live)}")
    # 2. registration
    with open(args.registration_json) as f:
        reg = json.load(f)
    dy, dx = float(reg["dy"]), float(reg["dx"])
    print(f"[link] registration: dy={dy:+.2f}px  dx={dx:+.2f}px")

    # 3. extract FISH signals
    sig = extract_signals(args.fish_dir, args.fov, channels, live, dy, dx,
                          args.half_y, args.half_x, args.quantile)
    print(f"[link] extracted {len(sig)} trenches × "
          f"{len(channels) * args.n_rounds} measurements  "
          f"elapsed={time.time() - t0:.0f}s")

    # 4. bits
    bits, bit_order = bits_from_signals(sig, channels, args.n_rounds,
                                         args.bit_thresh)
    print(f"[link] bit-encoding order ({len(bit_order)} bits): "
          f"{bit_order[:6]}...")
    sig["observed_barcode"] = [encode_barcode(bits[i])
                                for i in range(len(bits))]

    # 5. codebook
    cats = args.codebook_categories.split(",") if args.codebook_categories else None
    cb = load_codebook(args.codebook_tsv, only_categories=cats)
    print(f"[link] codebook loaded: {len(cb):,} entries")

    # 6. best match per trench — codebook is in BIT ORDER; convert it to
    #    FISH order via MARLIN_CYCLEORDER before hamming, since `bits` is
    #    already in FISH order.
    print(f"[link] matching observed barcodes to codebook (marlin order)...")
    cb_bits_codebook = np.array(
        [[int(c) for c in b] for b in cb["barcode"]], dtype=np.uint8)
    cb_bits_FISH = cb_bits_codebook[:, MARLIN_CYCLEORDER]
    best_cols = {"hamming_to_best": [], "best_barcodeid": [],
                 "best_match_id": [], "parent_gene_s": [], "category": []}
    for obs in bits:  # iterate over FISH-ordered observed bits
        d = (obs != cb_bits_FISH).sum(axis=1)
        j = int(np.argmin(d))
        row = cb.iloc[j]
        best_cols["hamming_to_best"].append(int(d[j]))
        best_cols["best_barcodeid"].append(row.get("barcodeid"))
        best_cols["best_match_id"].append(row.get("best_match_id"))
        best_cols["parent_gene_s"].append(row.get("parent_gene(s)"))
        best_cols["category"].append(row.get("category"))
    for k, v in best_cols.items():
        sig[k] = v

    out = os.path.join(args.out_dir, f"linked_fov{args.fov}.parquet")
    sig.to_parquet(out, index=False)
    print(f"[link] wrote {out}  ({len(sig)} trenches)")
    print(f"[link] elapsed total: {time.time() - t0:.0f}s")

    # quick summary
    print(f"\n[link] hamming-distance distribution:")
    h_counts = pd.Series(sig["hamming_to_best"]).value_counts().sort_index()
    for h, n in h_counts.items():
        print(f"  hamming={h}: {n} trenches  ({100*n/len(sig):.1f}%)")


if __name__ == "__main__":
    main()

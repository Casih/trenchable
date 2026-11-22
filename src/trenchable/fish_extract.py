#!/usr/bin/env python
"""FISH module — composite construction + trench detection + per-trench
per-(channel, round) signal extraction for a given FOV.

Pipeline (per FOV):
  1. Build a composite synthetic image by summing all fluorescent channels
     (Cy5, Cy7, GFP) across all rounds.  Used for trench detection — this
     avoids relying on BF (which won't be available in future experiments).
  2. Detect rows + per-row trench X-centres on the composite using the
     same hybrid period+peaks logic as extract_kymographs.
  3. For each (yc, xc) of the live-cell trenches, crop FISH (channel, round)
     in the same window and compute the mean intensity inside.
  4. Emit per-trench-per-(channel, round) parquet.

The bit ordering (0..29) is:
    bit i = round (i // 3 + 1), channel CHANNELS[i % 3]
i.e. round 1 Cy5, round 1 Cy7, round 1 GFP, round 2 Cy5, ...
This convention is configurable via --channel-order.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd

from .extract_kymographs import (  # noqa: E402
    detect_rows, detect_trenches_in_row,
    estimate_chip_period, hybrid_detect_trench_xs,
)


def list_fish_files(fish_dir: str, fov: int) -> dict[tuple[str, int], str]:
    """Return {(channel, round_t): path} for one FOV across all FISH files."""
    out: dict[tuple[str, int], str] = {}
    for p in sorted(glob.glob(os.path.join(fish_dir, f"fov={fov}_config=*_t=*.hdf5"))):
        base = os.path.basename(p)
        # fov=N_config=CH_t=T.hdf5
        ch = base.split("config=")[1].split("_")[0]
        t = int(base.split("t=")[1].split(".")[0])
        out[(ch, t)] = p
    return out


def load_fish_frame(path: str) -> np.ndarray:
    with h5py.File(path, "r") as h:
        return h["data"][:]


def build_composite(fish_dir: str, fov: int, channels: list[str]) -> np.ndarray:
    """Sum every (channel, round) frame for the given fluorescent channels."""
    files = list_fish_files(fish_dir, fov)
    composite = None
    for (ch, t), path in files.items():
        if ch not in channels:
            continue
        frame = load_fish_frame(path).astype(np.float32)
        composite = frame if composite is None else (composite + frame)
    if composite is None:
        raise ValueError(f"No fluorescent files found for FOV {fov} in {fish_dir}")
    return composite


def extract_per_trench_signals(fish_dir: str, fov: int, channels: list[str],
                               trench_positions: list[tuple[int, int]],
                               trench_len_y: int, trench_width_x: int
                               ) -> pd.DataFrame:
    """For each (yc, xc) in trench_positions, compute mean intensity inside
    the (trench_len_y, trench_width_x) window for every (channel, round)
    file.  Returns long-form parquet rows.
    """
    files = list_fish_files(fish_dir, fov)
    rounds = sorted({t for (ch, t) in files if ch in channels})
    print(f"[fish] FOV {fov}: channels={channels}, rounds={rounds}, "
          f"trenches={len(trench_positions)}")

    half_y = trench_len_y // 2
    half_x = trench_width_x // 2
    rows = []
    # Load each (ch, t) frame once and extract for all trenches
    for ch in channels:
        for t in rounds:
            path = files.get((ch, t))
            if path is None:
                continue
            frame = load_fish_frame(path)
            H, W = frame.shape
            for ti, (yc, xc) in enumerate(trench_positions):
                y_lo = yc - half_y; y_hi = y_lo + trench_len_y
                x_lo = xc - half_x; x_hi = x_lo + trench_width_x
                if y_lo < 0 or y_hi > H or x_lo < 0 or x_hi > W:
                    mean_val = np.nan
                    max_val = np.nan
                else:
                    sub = frame[y_lo:y_hi, x_lo:x_hi]
                    mean_val = float(sub.mean())
                    max_val = float(sub.max())
                rows.append((ti, yc, xc, ch, t, mean_val, max_val))
    df = pd.DataFrame(rows, columns=["trench_idx", "y_global", "x_global",
                                     "channel", "round", "mean_intensity",
                                     "max_intensity"])
    return df


def detect_trenches_on_composite(composite: np.ndarray,
                                 trench_len_y: int = 150,
                                 trench_width_x: int = 21,
                                 chip_period: int | None = None,
                                 ) -> tuple[list[int], list[list[int]],
                                            list[list[bool]]]:
    """Run row + hybrid X-trench detection on the composite image.

    Returns
    -------
    row_centres : list of detected Y-row centres
    per_row_x   : list, one entry per row, of detected X positions
    per_row_validated : same shape as per_row_x, True if validated by peak
    """
    # Use composite as if it were a single-timepoint stack
    stack = composite[None, :, :].astype(np.uint16)
    row_centres, _ = detect_rows(stack, y_percentile=85, row_smooth=21,
                                  min_row_distance=60)
    per_row_profiles = []
    for yc in row_centres:
        _, x_prof = detect_trenches_in_row(stack, yc,
                                            row_half_height=trench_len_y // 2,
                                            x_percentile=95, trench_smooth=5,
                                            min_trench_distance=18,
                                            x_thr_scale=0.4)
        denom = x_prof.max() - x_prof.min() + 1e-6
        per_row_profiles.append((x_prof - x_prof.min()) / denom)
    consensus_prof_s = np.convolve(np.median(np.stack(per_row_profiles), axis=0),
                                    np.ones(5) / 5, mode="same")
    period = chip_period or estimate_chip_period(consensus_prof_s,
                                                  min_period=10, max_period=60)
    xs, validated = hybrid_detect_trench_xs(consensus_prof_s, period or 15,
                                             snap_tol=4, x_thr_scale=0.4)
    return row_centres, [xs for _ in row_centres], [validated for _ in row_centres]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fish-dir", required=True)
    ap.add_argument("--fov", type=int, required=True)
    ap.add_argument("--channels", default="Cy5,Cy7,GFP",
                    help="Comma-separated fluorescent channels.")
    ap.add_argument("--chip-period", type=int, default=15)
    ap.add_argument("--trench-len-y", type=int, default=150)
    ap.add_argument("--trench-width-x", type=int, default=21)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    channels = args.channels.split(",")

    t0 = time.time()
    print(f"[fish] building composite for FOV {args.fov} "
          f"({channels} summed across rounds)...")
    composite = build_composite(args.fish_dir, args.fov, channels)
    print(f"[fish] composite shape={composite.shape}  "
          f"dtype={composite.dtype}  elapsed={time.time()-t0:.1f}s")

    out_comp = os.path.join(args.out_dir, f"composite_fov{args.fov}.npy")
    np.save(out_comp, composite.astype(np.float32))
    print(f"[fish] wrote {out_comp}")

    print(f"[fish] detecting trenches on composite...")
    row_centres, per_row_x, per_row_val = detect_trenches_on_composite(
        composite, args.trench_len_y, args.trench_width_x, args.chip_period)
    print(f"[fish] {len(row_centres)} rows, "
          f"{sum(len(xs) for xs in per_row_x)} trench positions total")

    # Build a per-trench metadata for the FISH detections
    fish_meta = []
    fti = 0
    for ri, (yc, xs, vs) in enumerate(zip(row_centres, per_row_x, per_row_val)):
        for ti, (xc, v) in enumerate(zip(xs, vs)):
            fish_meta.append(dict(file_idx=args.fov, file_trench_idx=fti,
                                  fov=args.fov, row=ri, trench=ti,
                                  y_global=int(yc), x_global=int(xc),
                                  validated=bool(v)))
            fti += 1
    fish_meta_df = pd.DataFrame(fish_meta)
    fish_meta_df.to_parquet(os.path.join(args.out_dir,
                                          f"fish_trenches_fov{args.fov}.parquet"),
                            index=False)
    print(f"[fish] wrote fish_trenches_fov{args.fov}.parquet  "
          f"({len(fish_meta_df)} trenches)")

    # Now extract per-trench, per-(channel, round) intensities
    positions = [(int(r["y_global"]), int(r["x_global"]))
                 for _, r in fish_meta_df.iterrows()]
    sig_df = extract_per_trench_signals(args.fish_dir, args.fov, channels,
                                         positions, args.trench_len_y,
                                         args.trench_width_x)
    sig_df.to_parquet(os.path.join(args.out_dir,
                                    f"fish_signals_fov{args.fov}.parquet"),
                      index=False)
    print(f"[fish] wrote fish_signals_fov{args.fov}.parquet  "
          f"({len(sig_df):,} rows)  total elapsed={time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

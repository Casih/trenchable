#!/usr/bin/env python
"""Extract per-trench kymographs from an .nd2 acquisition.

Algorithm:
  For each FOV:
    1. Read all T timepoints of `seg_channel` (e.g. mCherry).
    2. Detect trench rows along Y: compute Y-axis percentile profile per
       timepoint, median across t -> 1D signal; find peaks above threshold.
    3. For each detected row band, detect trenches along X: similar
       percentile-then-peaks within the row's Y-slab.
    4. Crop each (row, trench) to (T, trench_len_y, trench_width_x) per channel.
    5. Apply alternating orientation: flip every-other row in Y so cells in
       all trenches go from closed (low Y) to open (high Y) end.
    6. Save per-FOV HDF5 as kymograph_{fov}.hdf5 with one dataset per channel.
    7. Append metadata rows (file_idx, file_trench_idx, row, x, y, flip).

Output layout matches lDE20:
  <out-dir>/kymograph/kymograph_{fov}.hdf5    one per FOV
  <out-dir>/kymograph/metadata.parquet         (file_idx, file_trench_idx, ...)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from nd2reader import ND2Reader
from scipy.signal import find_peaks


def read_fov_all_t(nd2_path: str, fov: int, channel_idx: int,
                   T: int) -> np.ndarray:
    """Returns (T, H, W) uint16 stack for one FOV/channel across all timepoints."""
    with ND2Reader(nd2_path) as f:
        stack = np.empty((T, f.sizes["y"], f.sizes["x"]), dtype=np.uint16)
        for t in range(T):
            stack[t] = f.get_frame_2D(c=channel_idx, t=t, v=fov)
    return stack


def detect_rows(stack: np.ndarray, y_percentile: int = 85,
                row_smooth: int = 21, expected_n_rows: int | None = None,
                min_row_distance: int = 60,
                hybrid: bool = True,
                hybrid_p99_percentile: int = 99,
                hybrid_periodic_tol: int = 30) -> list[int]:
    """Find Y-axis row centres. Returns sorted list of Y-centre coordinates.

    With hybrid=True (default), two-stage detection:
      1. Height-based on p85 profile → anchor rows.
      2. Prominence-based on p99 profile → catches sparse rows.
         Accepted only if distance to nearest anchor matches a spacing
         already seen between anchors (chip pair/gap periodic pattern).
    Validated on 10 random FOVs to recover ~14 % more rows without regressing.
    """
    prof_per_t = np.percentile(stack, y_percentile, axis=2)
    prof = np.median(prof_per_t, axis=0)
    k = np.ones(row_smooth) / row_smooth
    prof_s = np.convolve(prof, k, mode="same")
    thr = prof_s.mean() + 0.3 * prof_s.std()
    peaks, _ = find_peaks(prof_s, distance=min_row_distance, height=thr)
    if expected_n_rows is not None and len(peaks) > expected_n_rows:
        heights = prof_s[peaks]
        peaks = peaks[np.argsort(-heights)[:expected_n_rows]]
        peaks.sort()
    anchors = peaks.tolist()

    if not hybrid:
        return anchors, prof_s

    # Stage 2 — p99 prominence detector
    prof_v2 = np.median(
        np.percentile(stack, hybrid_p99_percentile, axis=2), axis=0)
    prof_v2_s = np.convolve(prof_v2, k, mode="same")
    if len(anchors) >= 1:
        ref_h = float(np.median(prof_v2_s[anchors]))
        prom = ref_h * 0.05
    else:
        prom = prof_v2_s.std() * 0.1
    v2_peaks, _ = find_peaks(prof_v2_s, distance=max(80, min_row_distance),
                              prominence=prom)
    v2_peaks = v2_peaks.tolist()

    spacings = set()
    if len(anchors) >= 2:
        for d in np.diff(sorted(anchors)):
            spacings.add(int(round(d / 5) * 5))

    extras = []
    for c in v2_peaks:
        if any(abs(c - r) < 30 for r in anchors):
            continue
        if not spacings:
            extras.append(c); continue
        nearest = min(abs(c - r) for r in anchors)
        if any(abs(nearest - s) <= hybrid_periodic_tol for s in spacings):
            extras.append(c)
    return sorted(anchors + extras), prof_s


def detect_trenches_in_row(stack: np.ndarray, y_centre: int,
                           row_half_height: int,
                           x_percentile: int = 95,
                           trench_smooth: int = 5,
                           min_trench_distance: int = 18,
                           x_thr_scale: float = 0.4) -> list[int]:
    """Detect trench X centres within a row band. Returns sorted list."""
    H = stack.shape[1]
    y_lo = max(y_centre - row_half_height, 0)
    y_hi = min(y_centre + row_half_height, H)
    band = stack[:, y_lo:y_hi, :]
    prof_per_t = np.percentile(band, x_percentile, axis=1)               # (T, W)
    prof = np.median(prof_per_t, axis=0)                                 # (W,)
    k = np.ones(trench_smooth) / trench_smooth
    prof_s = np.convolve(prof, k, mode="same")
    thr = prof_s.min() + x_thr_scale * (prof_s.max() - prof_s.min())
    peaks, _ = find_peaks(prof_s, distance=min_trench_distance, height=thr)
    return peaks.tolist(), prof_s


def crop_trench(stack: np.ndarray, y_centre: int, x_centre: int,
                trench_len_y: int, trench_width_x: int,
                flip: bool) -> np.ndarray:
    """Crop one trench (T, trench_len_y, trench_width_x) from stack."""
    T, H, W = stack.shape
    half_w = trench_width_x // 2
    half_h = trench_len_y // 2
    y_lo = y_centre - half_h
    y_hi = y_lo + trench_len_y
    x_lo = x_centre - half_w
    x_hi = x_lo + trench_width_x
    if y_lo < 0 or y_hi > H or x_lo < 0 or x_hi > W:
        return None
    crop = stack[:, y_lo:y_hi, x_lo:x_hi]
    if flip:
        crop = crop[:, ::-1, ::-1].copy()
    return crop


def trench_persistence_profile(crop_3d: np.ndarray,
                               bg_quantile: float = 0.2,
                               bright_mult: float = 1.5) -> np.ndarray:
    """Per Y-row, fraction of frames where the row contains any pixel above
    a per-trench brightness threshold. Used to localise the mother end."""
    bg = float(np.quantile(crop_3d, bg_quantile))
    thr = max(bg * bright_mult, bg + 5.0)
    row_max = crop_3d.max(axis=2)
    return (row_max > thr).mean(axis=0)


def trench_needs_flip(crop_3d: np.ndarray, end_window: int = 15,
                      margin: float = 0.15) -> bool | None:
    """True if the mother is at HIGH Y (so the crop needs flipping to put
    mother at LOW Y, the codebase convention).  None if the two ends are
    indistinguishable.

    The mother sits at the closed end of the trench, so the Y-rows nearest
    that end are bright in nearly every frame.  The open end either has
    transient cells (low persistence) or dark padding outside the trench
    (zero persistence).
    """
    if crop_3d.size == 0:
        return None
    p = trench_persistence_profile(crop_3d)
    low_p = float(p[:end_window].mean())
    high_p = float(p[-end_window:].mean())
    if abs(low_p - high_p) < margin:
        return None
    return high_p > low_p


def estimate_chip_period(consensus_prof_s: np.ndarray,
                         min_period: int = 10, max_period: int = 60,
                         x_thr_scale: float = 0.4) -> int | None:
    """Estimate the chip's X-period (centre-to-centre trench distance) as
    the modal Δx between initial peaks detected on the smoothed consensus.

    Uses a permissive min_distance (smaller than expected period) so that all
    real peaks register, not just every-other one.  The modal Δx of those
    initial peaks is the period — even when some real trenches are missed,
    they create a small set of long Δx outliers that don't move the mode.
    """
    thr = consensus_prof_s.min() + x_thr_scale * (
        consensus_prof_s.max() - consensus_prof_s.min())
    init_peaks, _ = find_peaks(consensus_prof_s, distance=min_period - 2,
                                height=thr)
    if len(init_peaks) < 5:
        return None
    diffs = np.diff(init_peaks)
    diffs = diffs[(diffs >= min_period) & (diffs <= max_period)]
    if not len(diffs):
        return None
    # Use the mode (most common Δx) as the period estimate
    from collections import Counter
    return int(Counter(diffs.tolist()).most_common(1)[0][0])


def hybrid_detect_trench_xs(consensus_prof_s: np.ndarray, period: int,
                            snap_tol: int = 4,
                            peak_min_distance: int | None = None,
                            x_thr_scale: float = 0.4,
                            x_thr_pct: float = 90.0,
                            x_thr_floor: float = 1.15
                            ) -> tuple[list[int], list[bool]]:
    """Hybrid trench-X detector: place a regular grid at the chip period,
    snap each grid point to the nearest intensity peak (if within snap_tol);
    grid points with no nearby peak are recorded as 'empty trench positions'.

    A peak must rise x_thr_scale of the way from the profile's minimum to its
    x_thr_pct percentile (until 2026-10-08: to its maximum, which on a chip with
    a few very bright trenches put the bar above the ordinary ones: the 30 C
    one chip validated 12% of its positions with ~50% occupied), and
    at least x_thr_floor times the profile's median (the background), so that a
    nearly empty chip does not validate noise. On the 37 C chips the change
    adds 0-6% validated positions per FOV.

    Returns
    -------
    xs : list[int]   sorted X positions of every grid point
    validated : list[bool]   True if a peak was found within snap_tol
    """
    if peak_min_distance is None:
        peak_min_distance = max(6, period - 4)
    lo = consensus_prof_s.min()
    thr = max(lo + x_thr_scale * (np.percentile(consensus_prof_s, x_thr_pct) - lo),
              x_thr_floor * float(np.median(consensus_prof_s)))
    peaks, _ = find_peaks(consensus_prof_s, distance=peak_min_distance,
                          height=thr)

    # Find the best grid phase: the offset that maximizes peak validations.
    best_off, best_hits = 0, -1
    for off in range(period):
        grid = np.arange(off, len(consensus_prof_s), period)
        if not len(grid):
            continue
        if peaks.size:
            hits = int(
                (np.min(np.abs(peaks[None, :] - grid[:, None]), axis=1)
                 <= snap_tol).sum())
        else:
            hits = 0
        if hits > best_hits:
            best_hits, best_off = hits, off

    grid = np.arange(best_off, len(consensus_prof_s), period)
    snapped = grid.copy()
    validated = np.zeros(len(grid), dtype=bool)
    for i, g in enumerate(grid):
        if peaks.size:
            d = np.abs(peaks - g)
            j = int(np.argmin(d))
            if d[j] <= snap_tol:
                snapped[i] = peaks[j]
                validated[i] = True
    return snapped.tolist(), validated.tolist()


def decide_row_flip(stack: np.ndarray, x_centres: list[int], yc: int,
                    trench_len_y: int, trench_width_x: int,
                    n_sample: int = 6, fallback: bool = False) -> bool:
    """Per-row majority vote: crop a sample of trenches in this row, classify
    each by `trench_needs_flip`, return the majority decision.  Falls back
    to `fallback` only if every sampled trench was ambiguous."""
    H = stack.shape[1]
    half_w = trench_width_x // 2
    half_h = trench_len_y // 2
    y_lo = yc - half_h
    y_hi = y_lo + trench_len_y
    if y_lo < 0 or y_hi > H or not x_centres:
        return fallback
    step = max(1, len(x_centres) // n_sample)
    sample_xs = x_centres[::step][:n_sample]
    votes = []
    for xc in sample_xs:
        x_lo = xc - half_w; x_hi = x_lo + trench_width_x
        if x_lo < 0 or x_hi > stack.shape[2]:
            continue
        crop = stack[:, y_lo:y_hi, x_lo:x_hi]
        v = trench_needs_flip(crop)
        if v is not None:
            votes.append(v)
    if not votes:
        return fallback
    return sum(votes) > len(votes) / 2


def process_fov(args_tuple) -> dict:
    """Worker: extract all trenches from one FOV. Returns dict with metadata."""
    nd2_path, fov, channels_idx, T, params, out_dir, save_preview = args_tuple
    try:
        ch_names = list(channels_idx.keys())
        seg_ch = params["seg_channel"]
        seg_ci = channels_idx[seg_ch]
        stack_seg = read_fov_all_t(nd2_path, fov, seg_ci, T)
        # detect rows
        row_centres, row_profile = detect_rows(
            stack_seg, y_percentile=params["y_percentile"],
            row_smooth=params["row_smooth"],
            expected_n_rows=params["expected_n_rows"],
            min_row_distance=params["min_row_distance"],
        )
        if len(row_centres) == 0:
            return dict(fov=fov, status="no_rows", n_trenches=0,
                        row_centres=[], notes="")

        # build CONSENSUS X-positions across all rows (cells stack at the same X
        # in all rows of the same FOV, so combining them recovers all trenches
        # even from rows that happen to be dim).
        per_row_profiles = []
        for yc in row_centres:
            _, x_prof = detect_trenches_in_row(
                stack_seg, yc, row_half_height=params["trench_len_y"] // 2,
                x_percentile=params["x_percentile"],
                trench_smooth=params["trench_smooth"],
                min_trench_distance=params["min_trench_distance"],
                x_thr_scale=params["x_thr_scale"],
            )
            # normalise each row's profile to [0, 1] so dim rows contribute
            denom = x_prof.max() - x_prof.min() + 1e-6
            per_row_profiles.append((x_prof - x_prof.min()) / denom)
        consensus_prof = np.median(np.stack(per_row_profiles), axis=0)
        # smooth
        ck = np.ones(params["trench_smooth"]) / params["trench_smooth"]
        consensus_prof_s = np.convolve(consensus_prof, ck, mode="same")
        thr = consensus_prof_s.min() + params["x_thr_scale"] * (
            consensus_prof_s.max() - consensus_prof_s.min())
        # Hybrid trench detection: estimate chip period + snap to grid so
        # that empty trenches at expected positions are still recorded.
        if params.get("hybrid_detect", False):
            period = params.get("chip_period") or estimate_chip_period(
                consensus_prof_s, min_period=10, max_period=60,
                x_thr_scale=params["x_thr_scale"])
            if period is None:
                # fall back to legacy detection if period can't be estimated
                consensus_x, _ = find_peaks(
                    consensus_prof_s, distance=params["min_trench_distance"],
                    height=thr)
                consensus_x = consensus_x.tolist()
                validated_x = [True] * len(consensus_x)
                period_used = -1
            else:
                consensus_x, validated_x = hybrid_detect_trench_xs(
                    consensus_prof_s, period,
                    snap_tol=params.get("hybrid_snap_tol", 4),
                    x_thr_scale=params["x_thr_scale"])
                period_used = period
        else:
            consensus_x, _ = find_peaks(consensus_prof_s,
                                        distance=params["min_trench_distance"],
                                        height=thr)
            consensus_x = consensus_x.tolist()
            validated_x = [True] * len(consensus_x)
            period_used = -1
        per_row_x = [consensus_x for _ in row_centres]

        all_trenches = []
        row_flip_log = []
        for ri, yc in enumerate(row_centres):
            flip = decide_row_flip(stack_seg, consensus_x, yc,
                                   params["trench_len_y"],
                                   params["trench_width_x"])
            row_flip_log.append((ri, yc, flip))
            for ti, (xc, valid) in enumerate(zip(consensus_x, validated_x)):
                all_trenches.append((ri, ti, yc, xc, flip, valid))

        if not all_trenches:
            return dict(fov=fov, status="no_trenches", n_trenches=0,
                        row_centres=row_centres, notes="")

        # crop trenches across all channels
        TLY = params["trench_len_y"]; TWX = params["trench_width_x"]
        kymos = {ch: [] for ch in ch_names}
        kept = []
        for (ri, ti, yc, xc, flip, valid) in all_trenches:
            crop_seg = crop_trench(stack_seg, yc, xc, TLY, TWX, flip)
            if crop_seg is None:
                continue
            kymos[seg_ch].append(crop_seg)
            kept.append((ri, ti, yc, xc, flip, valid))

        # additional channels (e.g. BF)
        for ch in ch_names:
            if ch == seg_ch:
                continue
            ci = channels_idx[ch]
            stack_ch = read_fov_all_t(nd2_path, fov, ci, T)
            for (ri, ti, yc, xc, flip, valid) in kept:
                crop_ch = crop_trench(stack_ch, yc, xc, TLY, TWX, flip)
                if crop_ch is None:
                    kymos[ch].append(np.zeros((T, TLY, TWX), dtype=np.uint16))
                else:
                    kymos[ch].append(crop_ch)

        # save per-FOV HDF5
        out_path = os.path.join(out_dir, "kymograph", f"kymograph_{fov}.hdf5")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with h5py.File(out_path, "w") as h:
            for ch, arr_list in kymos.items():
                if not arr_list:
                    continue
                arr = np.stack(arr_list)             # (n_trenches, T, TLY, TWX)
                h.create_dataset(ch, data=arr, compression="gzip", compression_opts=4)

        meta_rows = []
        for fti, (ri, ti, yc, xc, flip, valid) in enumerate(kept):
            meta_rows.append(dict(
                file_idx=fov, file_trench_idx=fti, fov=fov,
                row=ri, trench=ti, y_global=int(yc), x_global=int(xc),
                # `flip` is the post-extract directive for downstream tools.
                # The crop was already standardized to mother-at-LOW-Y here,
                # so downstream should NOT flip.
                flip=False,
                # `extract_flipped` is informational — whether this trench
                # was flipped during extraction (i.e. its nd2-original
                # orientation had the mother at HIGH Y).
                extract_flipped=bool(flip),
                # `validated` — only meaningful when hybrid_detect is on.
                # True = a strong intensity peak supports the trench at this
                # X; False = grid position with no peak (likely empty trench).
                validated=bool(valid),
                # period used by hybrid detector for this FOV (or -1 for legacy)
                chip_period_used=int(period_used),
            ))

        # save preview for first few FOVs
        if save_preview:
            preview_path = os.path.join(out_dir, "previews", f"fov_{fov}_preview.png")
            os.makedirs(os.path.dirname(preview_path), exist_ok=True)
            fig, axes = plt.subplots(1, 3, figsize=(14, 5))
            mid_t = T // 2
            ax = axes[0]
            ax.imshow(stack_seg[mid_t], cmap="gray", vmin=np.percentile(stack_seg[mid_t], 2),
                      vmax=np.percentile(stack_seg[mid_t], 99), aspect="equal")
            for yc in row_centres:
                ax.axhline(yc, color="lime", lw=0.4, alpha=0.7)
            for ri, xs in enumerate(per_row_x):
                for xc in xs:
                    ax.scatter([xc], [row_centres[ri]], color="red", s=4)
            ax.set_title(f"fov={fov}  rows detected: {len(row_centres)}  "
                         f"trenches/row: {[len(x) for x in per_row_x]}", fontsize=8)

            ax = axes[1]
            ax.plot(row_profile, "k-", lw=0.8)
            for yc in row_centres:
                ax.axvline(yc, color="red", lw=0.6, alpha=0.7)
            ax.set_xlabel("Y"); ax.set_ylabel("intensity"); ax.set_title("row Y-profile", fontsize=9)

            ax = axes[2]
            # show 4 example crops
            if kept:
                n_show = min(8, len(kept))
                for k in range(n_show):
                    ax.imshow(kymos[seg_ch][k][mid_t],
                              extent=[k * 25, k * 25 + 21, 0, TLY], aspect="auto",
                              cmap="gray")
                ax.set_xlim(0, n_show * 25); ax.set_ylim(0, TLY)
                ax.set_title(f"sample trench crops at t={mid_t} ({n_show} of {len(kept)})",
                             fontsize=9)
                ax.set_xticks([]); ax.set_yticks([])
            plt.suptitle(f"FOV {fov} extraction preview", fontsize=10)
            plt.tight_layout()
            plt.savefig(preview_path, dpi=110, bbox_inches="tight"); plt.close()

        return dict(fov=fov, status="ok", n_trenches=len(kept),
                    row_centres=row_centres, n_per_row=[len(x) for x in per_row_x],
                    meta_rows=meta_rows)
    except Exception as e:
        import traceback
        return dict(fov=fov, status="error", n_trenches=0,
                    notes=f"{type(e).__name__}: {e}\n{traceback.format_exc()[:500]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nd2", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seg-channel", default="mCherry")
    ap.add_argument("--fovs", default="0",
                    help="comma-sep FOV indices or 'all' or 'first:N'")
    ap.add_argument("--clip-t", type=int, default=None,
                    help="truncate to this many timepoints")
    ap.add_argument("--trench-len-y", type=int, default=150)
    ap.add_argument("--trench-width-x", type=int, default=21)
    ap.add_argument("--expected-n-rows", type=int, default=None)
    ap.add_argument("--min-row-distance", type=int, default=60)
    ap.add_argument("--min-trench-distance", type=int, default=18)
    ap.add_argument("--y-percentile", type=int, default=85)
    ap.add_argument("--x-percentile", type=int, default=95)
    ap.add_argument("--x-thr-scale", type=float, default=0.4)
    ap.add_argument("--row-smooth", type=int, default=21)
    ap.add_argument("--trench-smooth", type=int, default=5)
    ap.add_argument("--flip-offset", type=int, default=0,
                    help="DEPRECATED — flip direction is now decided per-row "
                    "from the persistence profile.  Kept only for parameter "
                    "logging.")
    ap.add_argument("--hybrid-detect", action="store_true",
                    help="Use hybrid peak+grid trench detection: estimates "
                    "the chip's centre-to-centre period and snaps a regular "
                    "grid to intensity peaks.  Empty positions on the grid "
                    "are still recorded (with validated=False).")
    ap.add_argument("--chip-period", type=int, default=None,
                    help="Force chip period (px) when using --hybrid-detect. "
                    "If unset, the period is estimated from initial peaks.")
    ap.add_argument("--hybrid-snap-tol", type=int, default=4,
                    help="Max distance (px) between a grid point and the "
                    "nearest peak for the grid point to be 'validated'.")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-preview", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with ND2Reader(args.nd2) as f:
        T_total = f.sizes["t"]; n_fov = f.sizes["v"]; sy, sx = f.sizes["y"], f.sizes["x"]
        channels = f.metadata["channels"]
        channels_idx = {c: i for i, c in enumerate(channels)}
    T = args.clip_t or T_total
    print(f"[extract] nd2={args.nd2}  channels={channels}  size={sy}x{sx}  "
          f"T={T_total}->{T}  n_fov={n_fov}", flush=True)

    if args.fovs == "all":
        fov_list = list(range(n_fov))
    elif args.fovs.startswith("first:"):
        n = int(args.fovs.split(":")[1])
        fov_list = list(range(min(n, n_fov)))
    else:
        fov_list = [int(x) for x in args.fovs.split(",")]
    print(f"[extract] processing {len(fov_list)} FOV(s)", flush=True)

    params = dict(
        seg_channel=args.seg_channel,
        trench_len_y=args.trench_len_y, trench_width_x=args.trench_width_x,
        expected_n_rows=args.expected_n_rows,
        min_row_distance=args.min_row_distance,
        min_trench_distance=args.min_trench_distance,
        y_percentile=args.y_percentile, x_percentile=args.x_percentile,
        x_thr_scale=args.x_thr_scale,
        row_smooth=args.row_smooth, trench_smooth=args.trench_smooth,
        flip_offset=args.flip_offset,
        hybrid_detect=args.hybrid_detect,
        chip_period=args.chip_period,
        hybrid_snap_tol=args.hybrid_snap_tol,
    )
    with open(os.path.join(args.out_dir, "kymograph_params.json"), "w") as fh:
        json.dump(params, fh, indent=2, default=str)

    payloads = [(args.nd2, fov, channels_idx, T, params, args.out_dir,
                 i < args.n_preview) for i, fov in enumerate(fov_list)]

    all_results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_fov, p): p[1] for p in payloads}
        for n_done, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            all_results.append(r)
            elapsed = time.time() - t0
            print(f"[extract] {n_done:>4}/{len(fov_list)}  fov={r['fov']}  "
                  f"status={r['status']}  n_trenches={r['n_trenches']}  "
                  f"({elapsed:.0f}s)", flush=True)

    ok = [r for r in all_results if r["status"] == "ok"]
    total_trenches = sum(r["n_trenches"] for r in ok)
    print(f"\n[extract] DONE. {len(ok)}/{len(fov_list)} FOVs ok, "
          f"{total_trenches:,} total trenches", flush=True)
    if ok:
        all_meta = []
        for r in ok:
            all_meta.extend(r["meta_rows"])
        meta_df = pd.DataFrame(all_meta)
        meta_path = os.path.join(args.out_dir, "kymograph", "metadata.parquet")
        meta_df.to_parquet(meta_path, index=False)
        print(f"[extract] wrote {meta_path}  ({len(meta_df):,} rows)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
extract_kymographs_v2 — v5 extraction architecture.

Differences from v1 (`extract_kymographs.py`):
  1. Intra-live registration: each frame phase-correlated to frame 0
     (subpixel), shifts applied in-memory before detection. Removes the
     2.5–11 px stage drift we measured.
  2. Mother-anchored asymmetric crop: each row's crop is anchored on the
     mother end with a small back margin past it, extending toward the
     open end by trench_len_y. For paired rows, mother_y = pair midpoint.
     For isolated rows, mother_y from intensity persistence.
  3. Live→FISH registration: load FISH BF for each FOV, phase-correlate to
     live BF max-projection, save (dy_fish, dx_fish) in metadata so FISH
     coordinates are derivable from live without NN search.
  4. Tighter detection defaults: trench_width_x=13, min_row_distance=100,
     chip_period=15 (forced, no per-FOV auto-estimate), min_row_amplitude
     gate, drop empty grid positions.
  5. Full T retained (no --clip-t default).
  6. Lane review : every FOV's lane (row) decisions are recorded in
     <lanes-dir>/lanes_fov<N>.json (all candidate placements with their p90 scores, the chosen crop
     window, rows gated out) plus a 2x-downsampled registered max projection preview_fov<N>.npz.
     --lanes-override <json> forces per-row placements (centred / low / high with a mother_y / drop /
     added rows) after detection; --detect-only writes the lane records without cropping. Running a
     subset of FOVs merges into an existing metadata.parquet instead of replacing it. With no
     override file the crops are identical to before.

Inputs
------
--nd2                  /path/to/Experiment.nd2
--fish-dir             /path/to/FISH/   (the directory of FISH BF/Cy5/Cy7/GFP/RFP HDF5s)
--out-dir              output dir (will hold kymograph_*.hdf5 + metadata.parquet)
--seg-channel          default mCherry
--fovs                 e.g. 0,1,2 or "all" or "first:N"
--trench-len-y         default 150
--back-margin          default 10
--trench-width-x       default 13
--chip-period          default 15 (forced)
--pair-max-spacing     default 200 (max yc-distance to consider rows a pair)
--min-row-distance     default 100
--min-row-amplitude    default 1500
--hybrid-snap-tol      default 4
--skip-intra-live      flag: don't register frames within a FOV
--skip-fish-reg        flag: don't compute live→FISH transform
--workers              default os.cpu_count()
--lanes-dir            default <out-dir>/lanes   (lane records + previews)
--lanes-override       JSON of per-FOV lane overrides (see apply_lane_overrides)
--detect-only          record lanes and previews only; no crops, no metadata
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
from scipy import ndimage as ndi

warnings.filterwarnings("ignore")

# Reuse helpers that haven't changed.
HERE = os.path.dirname(os.path.abspath(__file__))
from .extract_kymographs import (  # noqa: E402
    detect_rows, hybrid_detect_trench_xs, trench_persistence_profile,
)

# Convolution kernel used everywhere
def _smooth_1d(arr: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return arr.astype(np.float32)
    kern = np.ones(k, dtype=np.float32) / k
    return np.convolve(arr.astype(np.float32), kern, mode="same")


# ---------- registration ----------

def register_intra_live(stack: np.ndarray, upsample_factor: int = 10) -> np.ndarray:
    """Per-frame translation against frame 0. Returns per-frame (dy, dx)
    array shape (T, 2). The translations align frame_t to frame 0:
        registered_t = shift(frame_t, (-dy_t, -dx_t))
    """
    from skimage.registration import phase_cross_correlation
    T = stack.shape[0]
    ref = stack[0].astype(np.float32)
    shifts = np.zeros((T, 2), dtype=np.float32)
    for t in range(1, T):
        s, _, _ = phase_cross_correlation(
            ref, stack[t].astype(np.float32),
            upsample_factor=upsample_factor)
        shifts[t] = s
    return shifts


def apply_intra_live_shifts(stack: np.ndarray,
                            shifts: np.ndarray) -> np.ndarray:
    """Apply per-frame shifts to align all frames to frame 0. Uses
    scipy.ndimage.shift (linear interp). Returns aligned stack with the
    same dtype as input."""
    out = np.empty_like(stack)
    out[0] = stack[0]
    for t in range(1, stack.shape[0]):
        out[t] = ndi.shift(stack[t], shift=shifts[t], order=1,
                           mode="nearest").astype(stack.dtype)
    return out


def register_live_to_fish(live_bf_2d: np.ndarray,
                          fish_bf_2d: np.ndarray,
                          upsample_factor: int = 10) -> tuple[float, float]:
    """Phase correlate live BF (e.g., last-frame or max-projection) against
    FISH BF. Returns (dy, dx) such that fish_bf ≈ shift(live_bf, (dy, dx)).
    Equivalently: FISH(y, x) corresponds to live(y - dy, x - dx).
    """
    from skimage.registration import phase_cross_correlation
    s, _, _ = phase_cross_correlation(
        fish_bf_2d.astype(np.float32),
        live_bf_2d.astype(np.float32),
        upsample_factor=upsample_factor)
    return float(s[0]), float(s[1])


# ---------- detection ----------

def detect_rows_and_period(stack: np.ndarray,
                           chip_period: int = 15,
                           min_row_distance: int = 100,
                           min_row_amplitude: float = 1500.0,
                           hybrid_snap_tol: int = 4,
                           y_percentile: int = 85,
                           row_smooth: int = 21,
                           x_percentile: int = 95,
                           trench_smooth: int = 5,
                           trench_len_y: int = 150,
                           report: dict | None = None,
                           forced_rows: list[int] | None = None):
    """Detect rows + the validated trench grid (shared across rows) using
    the chip period and the surviving (amplitude-passed) row consensus.

    Returns
    -------
    good_rows : list[int]   y-centres of rows that passed the amplitude gate
    x_centres : list[int]   shared trench x-centres (grid)
    validated : list[bool]  per-position: True if the consensus had a peak
                             within snap_tol px
    """
    H = stack.shape[1]
    if forced_rows is not None:          # x grid from given rows (threshold lanes), no amplitude gate
        rows, min_row_amplitude = list(forced_rows), -np.inf
    else:
        rows, _ = detect_rows(stack, y_percentile=y_percentile,
                              row_smooth=row_smooth, expected_n_rows=None,
                              min_row_distance=min_row_distance)

    # Amplitude-gate each row using its own x-profile
    good_rows, profiles = [], []
    if report is not None and forced_rows is None:
        report["rows_detected"] = [int(r) for r in rows]
        report["rows_gated_out"] = []
    for yc in rows:
        y_lo = max(yc - trench_len_y // 2, 0)
        y_hi = min(yc + trench_len_y // 2, H)
        band = stack[:, y_lo:y_hi, :]
        prof = np.median(np.percentile(band, x_percentile, axis=1), axis=0)
        prof_s = _smooth_1d(prof, trench_smooth)
        row_amplitude = float(prof_s.max() - np.median(prof_s))
        if row_amplitude < min_row_amplitude:
            if report is not None and forced_rows is None:
                report["rows_gated_out"].append(dict(yc=int(yc), amplitude=round(row_amplitude, 1)))
            continue
        good_rows.append(yc)
        profiles.append(prof_s)

    if not profiles:
        return [], [], []

    consensus = np.median(np.vstack(profiles), axis=0)
    x_centres, validated = hybrid_detect_trench_xs(
        consensus, chip_period, snap_tol=hybrid_snap_tol)
    return good_rows, x_centres, validated


# ---------- mother-anchored asymmetric crop ----------

def determine_mother_per_row(good_rows: list[int], stack: np.ndarray,
                             x_centres: list[int], validated: list[bool],
                             pair_max_spacing: int = 200,
                             trench_len_y: int = 150):
    """For each row in good_rows, determine:
      - mother_y : y-coordinate of the mother end (in FOV)
      - mother_side : 'low' if mother is at SMALLER y than yc, else 'high'
      - pair_partner_yc : y-centre of the partner row (-1 if isolated)
      - source : 'pair_midpoint' or 'persistence' or 'fallback'

    For paired rows (neighbour within `pair_max_spacing`), mother_y is the
    pair midpoint. For isolated rows, mother_y is found by intensity
    persistence on a generous symmetric sample crop.
    """
    sorted_rows = sorted(good_rows)
    result = {}
    for i, yc in enumerate(sorted_rows):
        upper = sorted_rows[i - 1] if i > 0 else None
        lower = sorted_rows[i + 1] if i < len(sorted_rows) - 1 else None
        upper_d = (yc - upper) if upper is not None else float("inf")
        lower_d = (lower - yc) if lower is not None else float("inf")
        partner_yc = None
        mother_y = None
        mother_side = None
        source = None
        if min(upper_d, lower_d) <= pair_max_spacing:
            if upper_d <= lower_d:
                partner_yc = upper
                mother_y = int((yc + upper) / 2)
                mother_side = "low"  # mother at smaller y than yc
            else:
                partner_yc = lower
                mother_y = int((yc + lower) / 2)
                mother_side = "high"
            source = "pair_midpoint"
        else:
            # Isolated row — use persistence-based mother detection on a
            # sample of validated trenches.
            valids = [x for x, v in zip(x_centres, validated) if v]
            if not valids:
                # No validated trenches in this row → cannot determine
                # mother direction; fall back to symmetric centred on yc.
                mother_y = yc
                mother_side = None
                source = "fallback"
            else:
                # Sample a few trenches and compute their persistence
                # profile on a large symmetric crop around yc.
                H = stack.shape[1]
                y_lo = max(yc - trench_len_y, 0)
                y_hi = min(yc + trench_len_y, H)
                step = max(1, len(valids) // 8)
                pers_accum = None
                for xc in valids[::step][:8]:
                    x_lo = max(xc - 7, 0); x_hi = min(xc + 7, stack.shape[2])
                    crop = stack[:, y_lo:y_hi, x_lo:x_hi]
                    p = trench_persistence_profile(crop)
                    if pers_accum is None:
                        pers_accum = p
                    else:
                        pers_accum = pers_accum + p
                pers_accum = pers_accum / len(valids[::step][:8])
                # mother is at the end with consistently high persistence
                end_w = min(15, len(pers_accum) // 4)
                low_p = float(pers_accum[:end_w].mean())
                high_p = float(pers_accum[-end_w:].mean())
                if abs(low_p - high_p) < 0.15:
                    mother_side = None
                    mother_y = yc
                    source = "fallback"
                elif low_p > high_p:
                    mother_side = "low"
                    mother_y = max(yc - trench_len_y, 0) + np.argmax(pers_accum[:trench_len_y])
                    source = "persistence"
                else:
                    mother_side = "high"
                    # Constrain argmax to the high half (mirror of low branch).
                    # The previous code argmax'd over the full profile, which
                    # could place mother_y in the LOW half while still
                    # labeling 'high' — producing a crop pointing the wrong
                    # way. Fixed: 2026-06-06.
                    base = max(yc - trench_len_y, 0)
                    high_off = trench_len_y + int(np.argmax(pers_accum[trench_len_y:]))
                    mother_y = base + high_off
                    source = "persistence"
        result[yc] = dict(mother_y=int(mother_y),
                          mother_side=mother_side,
                          pair_partner_yc=int(partner_yc) if partner_yc is not None else -1,
                          source=source)
    return result


# ---------- row-level signal validation ----------

def _row_p90_score(stack_max: np.ndarray, mother_y: int,
                    mother_side: str | None,
                    x_centres: list[int], validated: list[bool],
                    trench_len_y: int, back_margin: int, trench_width_x: int,
                    p90_cap: float = 5000.0) -> float:
    """For a candidate (mother_y, side), sample p90 of stack_max inside the
    asymmetric/symmetric crop at every validated x_centre and return the
    median (capped). This is the per-row 'how many cells does this bbox
    capture' score used to validate the mother choice."""
    H, W = stack_max.shape
    half_w = trench_width_x // 2
    if mother_side == "low":
        y_lo, y_hi = mother_y - back_margin, mother_y + trench_len_y
    elif mother_side == "high":
        y_lo, y_hi = mother_y - trench_len_y, mother_y + back_margin
    else:
        half = (trench_len_y + back_margin) // 2
        y_lo, y_hi = mother_y - half, mother_y + half
    y_lo = max(0, y_lo); y_hi = min(H, y_hi)
    if y_hi <= y_lo:
        return 0.0
    vals = []
    for xc, ok in zip(x_centres, validated):
        if not ok:
            continue
        x_lo = max(0, xc - half_w); x_hi = min(W, xc + half_w + (trench_width_x % 2))
        if x_hi <= x_lo:
            continue
        patch = stack_max[y_lo:y_hi, x_lo:x_hi]
        p = float(np.percentile(patch, 90))
        vals.append(min(p, p90_cap))
    if not vals:
        return 0.0
    return float(np.median(vals))


def validate_and_correct_mother(stack_max: np.ndarray, yc: int,
                                 mi: dict, x_centres, validated,
                                 trench_len_y: int, back_margin: int,
                                 trench_width_x: int,
                                 min_p90: float = 900.0,
                                 min_edge: float = 80.0) -> dict:
    """Given the raw mother_info dict for one row, score it and possibly
    replace it with a better candidate.

    Candidates considered:
      1. raw (mother_y, mother_side) as detected
      2. symmetric fallback centered on raw mother_y (mother_side=None)
      3. label flip (high<->low) keeping mother_y
      4. symmetric fallback centered on row_yc

    The candidate with the highest score wins. If the winner's score is
    below `min_p90`, the row is marked DROP (returns mi unchanged with
    `dropped_reason='dim_signal'`)."""
    raw_y    = int(mi["mother_y"])
    raw_side = mi["mother_side"]
    candidates = []
    candidates.append(("raw", raw_y, raw_side))
    candidates.append(("symmetric_at_raw_y", raw_y, None))
    if raw_side == "low":
        candidates.append(("label_flip_to_high", raw_y, "high"))
    elif raw_side == "high":
        candidates.append(("label_flip_to_low", raw_y, "low"))
    candidates.append(("symmetric_at_yc", yc, None))

    scored = []
    for name, my, side in candidates:
        s = _row_p90_score(stack_max, my, side, x_centres, validated,
                            trench_len_y, back_margin, trench_width_x)
        scored.append((name, my, side, s))
    scored.sort(key=lambda x: x[3], reverse=True)
    best_name, best_y, best_side, best_score = scored[0]

    # If asymmetric won but only by a small margin over symmetric, prefer
    # symmetric: asymmetric crop pointing into empty space at the open end
    # often scores ~the same as a symmetric crop centered on the row.
    if best_side in ("low", "high"):
        sym_match = [s for s in scored if s[2] is None]
        if sym_match:
            sym = max(sym_match, key=lambda x: x[3])
            if (best_score - sym[3]) < min_edge:
                best_name, best_y, best_side, best_score = (
                    f"symmetric_pref({best_name})", sym[1], None, sym[3])

    out = dict(mi)
    out["candidates"] = [dict(name=n, mother_y=int(y), side=s, score=round(float(sc), 1)) for n, y, s, sc in scored]
    if best_score < min_p90:
        out["dropped_reason"] = "dim_signal"
        out["p90_score"] = best_score
        return out
    out["mother_y"] = int(best_y)
    out["mother_side"] = best_side
    if best_name != "raw":
        out["source"] = (mi.get("source") or "") + f"+validated[{best_name}]"
    else:
        out["source"] = (mi.get("source") or "") + "+validated[raw]"
    out["p90_score"] = best_score
    return out


# ---------- FISH y-profile consensus ----------

def fish_y_profile_for_fov(fish_dir: str, fov: int) -> np.ndarray | None:
    """Sum across all fluorescent FISH bits, collapse x → 1D y-profile.
    Returns None if no FISH files for this FOV."""
    import glob, re
    file_rx = re.compile(
        r"fov=(?P<fov>\d+)_config=(?P<ch>[^_]+)_t=(?P<t>\d+)\.hdf5$")
    acc = None
    for p in glob.glob(os.path.join(fish_dir, f"fov={fov}_*.hdf5")):
        m = file_rx.search(p)
        if not m or m["ch"] not in ("GFP", "RFP", "Cy5", "Cy7"):
            continue
        with h5py.File(p, "r") as h:
            fr = h["data"][:].astype(np.float32)
        acc = fr if acc is None else acc + fr
    if acc is None:
        return None
    return acc.mean(axis=1)


def filter_rows_by_fish_consensus(good_rows: list[int],
                                   stack_max: np.ndarray,
                                   fish_y_prof: np.ndarray,
                                   tol_y: int = 25) -> tuple[list[int], dict]:
    """Drop live rows that don't have a matching peak in the FISH profile.
    Returns (kept_rows, dict[yc] -> 'kept'|'dropped_no_fish_peak')."""
    from scipy.signal import find_peaks
    def norm(x):
        return (x - np.percentile(x, 5)) / max(1e-6,
                np.percentile(x, 99.5) - np.percentile(x, 5))
    fish_n = norm(fish_y_prof.astype(np.float32))
    fish_peaks, _ = find_peaks(fish_n, height=0.15, distance=100,
                                prominence=0.10)
    decisions = {}
    kept = []
    for yc in good_rows:
        # find closest FISH peak
        if len(fish_peaks) == 0:
            decisions[yc] = "no_fish_peaks"
            continue
        d = np.abs(fish_peaks - yc).min()
        if d <= tol_y:
            decisions[yc] = "kept"
            kept.append(yc)
        else:
            decisions[yc] = f"dropped_no_fish_peak(d={int(d)})"
    return kept, decisions


def crop_trench_asymmetric(stack: np.ndarray, mother_y: int,
                           mother_side: str | None, x_centre: int,
                           trench_len_y: int, back_margin: int,
                           trench_width_x: int) -> np.ndarray | None:
    """Asymmetric crop anchored on the mother end.

    Returns array (T, H_crop, W_crop) where:
      - H_crop = trench_len_y + back_margin
      - Mother sits at back_margin from the "mother" edge of the crop
      - Open end at the opposite edge of the crop
      - The output is always oriented MOTHER-AT-LOW-Y (we flip when
        mother_side == 'high').

    For mother_side == None (fallback), produces a symmetric crop centred
    on mother_y (which equals yc in this case).
    """
    T, H, W = stack.shape
    half_w = trench_width_x // 2
    x_lo = x_centre - half_w
    x_hi = x_lo + trench_width_x
    if x_lo < 0 or x_hi > W:
        return None

    if mother_side == "low":
        # mother at smaller y; open end at larger y. Crop:
        # y_lo = mother_y - back_margin, y_hi = mother_y + trench_len_y
        y_lo = mother_y - back_margin
        y_hi = mother_y + trench_len_y
        flip_y = False  # already mother-at-low
    elif mother_side == "high":
        # mother at larger y; open end at smaller y. Crop:
        # y_lo = mother_y - trench_len_y, y_hi = mother_y + back_margin
        y_lo = mother_y - trench_len_y
        y_hi = mother_y + back_margin
        flip_y = True   # need to flip so mother ends at low y
    else:
        # fallback symmetric
        half = (trench_len_y + back_margin) // 2
        y_lo = mother_y - half
        y_hi = y_lo + (trench_len_y + back_margin)
        flip_y = False

    if y_lo < 0 or y_hi > H:
        return None
    crop = stack[:, y_lo:y_hi, x_lo:x_hi]
    if flip_y:
        crop = crop[:, ::-1, :]
    return crop.copy()


# ---------- lane review (2026-10-02) ----------

def crop_window(mother_y: int, mother_side: str | None, trench_len_y: int, back_margin: int):
    """(y_lo, y_hi) of the crop window in FOV coordinates (same rule as crop_trench_asymmetric)."""
    if mother_side == "low":
        return mother_y - back_margin, mother_y + trench_len_y
    if mother_side == "high":
        return mother_y - trench_len_y, mother_y + back_margin
    half = (trench_len_y + back_margin) // 2
    return mother_y - half, mother_y - half + trench_len_y + back_margin


def apply_lane_overrides(good_rows: list[int], mother_info: dict, ov: dict, match_tol: int = 15):
    """Apply one FOV's overrides from the --lanes-override file:
        {"rows": {"<yc>": {"placement": "centred" | "low" | "high" | "drop", "mother_y": <int>}},
         "add":  [{"yc": <int>, "placement": "centred" | "low" | "high", "mother_y": <int>}],
         "replace": [ same entries as "add" ]}
    "replace" discards every detected row and uses exactly the listed lanes (e.g. the lanes found by
    thresholding the y profile in the lane review); "rows"/"add" are then ignored.
    'centred' = symmetric window centred on mother_y (default: the row's yc); 'low'/'high' = one-sided
    window with the mother end at mother_y (required) on the low/high-y side; 'drop' removes the row.
    A <yc> key matches the detected row within match_tol px. Returns (rows, mother_info, log)."""
    log = []
    rows = list(good_rows)
    if ov.get("replace") is not None:
        rows, mother_info = [], {}
        log.append(dict(result=f"replaced all detected rows with {len(ov['replace'])} lane(s)"))
        for a in ov["replace"]:
            yc, pl = int(a["yc"]), a.get("placement", "centred")
            mother_info[yc] = dict(mother_y=int(a.get("mother_y", yc)), mother_side=None if pl == "centred" else pl,
                                   pair_partner_yc=-1, source=f"override[add:{pl}]")
            rows.append(yc)
        ov = {k: v for k, v in ov.items() if k != "replace"}
    for key, o in (ov.get("rows") or {}).items():
        want = int(key)
        cand = [r for r in rows if abs(r - want) <= match_tol]
        if not cand:
            log.append(dict(yc=want, result="no detected row within tolerance; ignored")); continue
        yc = min(cand, key=lambda r: abs(r - want))
        pl = o.get("placement")
        if pl == "drop":
            rows.remove(yc); mother_info.pop(yc, None)
            log.append(dict(yc=yc, result="dropped")); continue
        mi = dict(mother_info.get(yc, dict(pair_partner_yc=-1, source="")))
        if pl == "centred":
            mi.update(mother_y=int(o.get("mother_y", yc)), mother_side=None)
        elif pl in ("low", "high"):
            if "mother_y" not in o:
                log.append(dict(yc=yc, result=f"placement {pl} needs mother_y; ignored")); continue
            mi.update(mother_y=int(o["mother_y"]), mother_side=pl)
        else:
            log.append(dict(yc=yc, result=f"unknown placement {pl!r}; ignored")); continue
        mi["source"] = f"override[{pl}]"
        mi.pop("dropped_reason", None)
        mother_info[yc] = mi
        log.append(dict(yc=yc, result=f"set {pl} mother_y={mi['mother_y']}"))
    for a in ov.get("add") or []:
        yc, pl = int(a["yc"]), a.get("placement", "centred")
        my = int(a.get("mother_y", yc))
        if pl in ("low", "high") and "mother_y" not in a:
            log.append(dict(yc=yc, result=f"added row with {pl} needs mother_y; ignored")); continue
        mother_info[yc] = dict(mother_y=my, mother_side=None if pl == "centred" else pl,
                               pair_partner_yc=-1, source=f"override[add:{pl}]")
        if yc not in rows: rows.append(yc)
        log.append(dict(yc=yc, result=f"added {pl} mother_y={my}"))
    return sorted(rows), mother_info, log


def write_lane_record(cfg: dict, fov: int, stack: np.ndarray | None, record: dict):
    """lanes_fov<N>.json (decisions) + preview_fov<N>.npz (2x max-pooled registered max projection)."""
    d = cfg.get("lanes_dir")
    if not d:
        return
    os.makedirs(d, exist_ok=True)
    if stack is not None:
        mx = stack.max(axis=0)
        H2, W2 = mx.shape[0] // 2 * 2, mx.shape[1] // 2 * 2
        prev = mx[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).max(axis=(1, 3)).astype(np.uint16)
        np.savez_compressed(os.path.join(d, f"preview_fov{fov}.npz"), max_projection_2x=prev)
    import json
    tmp = os.path.join(d, f"lanes_fov{fov}.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(record, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, os.path.join(d, f"lanes_fov{fov}.json"))


# ---------- nd2 IO ----------

from .movie import load_fov_stack  # reads .nd2 or the HDF5 movie format (movie.py)


def load_fish_bf(fish_dir: str, fov: int, cycle: int = 1) -> np.ndarray | None:
    path = os.path.join(fish_dir, f"fov={fov}_config=BF_t={cycle}.hdf5")
    if not os.path.exists(path):
        return None
    with h5py.File(path, "r") as h:
        return h["data"][:]


BF_MIN_RANGE = 100.0     # FISH brightfield p99 - p1 below this = blank image (camera noise only; rep2, rep3)
MAX_FISH_SHIFT = 40.0    # px: every measured movie-to-FISH shift on these chips is within ~5 px


FLUOR_MIN_CORR = 0.2     # min correlation for the fluorescence x match to be trusted (one chip's FISH was too weak)
FLUOR_MIN_GAIN = 0.05    # the match must beat "no shift" clearly; otherwise 0 is kept (the x estimate is +-2 px)


def fish_dx_from_fluor(live_prev, fish_prev, x_first, x_last):
    """Sideways (x) movie-to-FISH shift from the FISH fluorescence, for chips with a blank brightfield (dy is not
    measurable this way: biased ~5 px; see lane_geometry.register_fluor). Returns (dx, how)."""
    from . import lane_geometry as G
    x0, x1 = (x_first or 0) // 2, (x_last // 2 if x_last is not None else live_prev.shape[1])
    dy, dx, c, c0 = G.register_fluor(live_prev[:, x0:x1].astype(np.float32), fish_prev[:, x0:x1].astype(np.float32))
    if c < FLUOR_MIN_CORR or c - c0 < FLUOR_MIN_GAIN:
        return 0.0, f"x_kept_0(fluorescence corr {c0:.2f} at 0, {c:.2f} at {dx:+.1f})"
    return float(dx), f"x_from_fluorescence(corr {c0:.2f} at 0 -> {c:.2f} at {dx:+.1f})"


def fish_shift(live_max, fish_bf, live_prev=None, fish_prev=None, x_first=None, x_last=None):
    """(dy, dx, how). Phase correlation of the movie's max projection against the FISH brightfield, when the
    brightfield shows something. A blank brightfield (rep2 and rep3 chips: ~21 counts of camera noise) makes
    the correlation land on a random shift hundreds of px off (2026-10-05: in the first run this misplaced the
    FISH windows of every FOV of two chips and a quarter of a third); then, and for any shift larger than
    MAX_FISH_SHIFT, the shift is set to 0 and recorded as assumed."""
    if fish_bf is None:
        return 0.0, 0.0, "assumed_0_no_brightfield"
    rng = float(np.percentile(fish_bf[::4, ::4], 99) - np.percentile(fish_bf[::4, ::4], 1))
    if rng < BF_MIN_RANGE:
        # blank brightfield (seen on several chips): y assumed 0; x measured from the FISH fluorescence (one chip sat ~4.5 px off)
        if live_prev is not None and fish_prev is not None:
            dx, how = fish_dx_from_fluor(live_prev, fish_prev, x_first, x_last)
            return 0.0, dx, f"y_assumed_0_blank_brightfield(range {rng:.0f}),{how}"
        return 0.0, 0.0, f"assumed_0_blank_brightfield(range {rng:.0f})"
    try:
        dy, dx = register_live_to_fish(live_max, fish_bf, upsample_factor=10)
    except Exception:
        return 0.0, 0.0, "assumed_0_registration_error"
    if max(abs(dy), abs(dx)) > MAX_FISH_SHIFT:
        return 0.0, 0.0, f"assumed_0_implausible({dy:.0f},{dx:.0f})"
    return dy, dx, "measured"


# ---------- per-FOV worker ----------

def _remove_stale(cfg: dict, fov: int):
    """When a re-run of this FOV produces no crops, delete an older kymograph so that the kymograph
    files and metadata.parquet stay consistent (detect-only runs never delete anything)."""
    if cfg.get("detect_only"):
        return
    p = os.path.join(cfg["out_dir"], f"kymograph_{fov}.hdf5")
    if os.path.exists(p):
        os.remove(p)


def process_fov(payload: dict) -> dict:
    cfg = payload["cfg"]
    fov = payload["fov"]
    t0 = time.time()
    record = dict(fov=fov, params={k: cfg[k] for k in ("trench_len_y", "back_margin", "trench_width_x", "chip_period",
                                                     "pair_max_spacing", "min_row_distance", "min_row_amplitude",
                                                     "validate_min_p90", "validate_min_edge")})
    seg_stack = None
    try:
        seg_stack = load_fov_stack(cfg["nd2_path"], fov, cfg["seg_channel"])
        T_total, H, W = seg_stack.shape
        # Also load BF for FISH registration (single frame max-projection)
        # We load BF when we need it (after detection) to keep memory low.

        # --- Pass A: intra-live registration ---
        shifts = None
        if not cfg["skip_intra_live"]:
            shifts = register_intra_live(seg_stack, upsample_factor=10)
            seg_stack = apply_intra_live_shifts(seg_stack, shifts)
            drift_max = float(np.linalg.norm(shifts, axis=1).max())
        else:
            drift_max = float("nan")

        record.update(H=int(H), W=int(W), T=int(T_total), drift_max_px=drift_max)
        # --- Detection ---
        good_rows, x_centres, validated = detect_rows_and_period(
            seg_stack,
            chip_period=cfg["chip_period"],
            min_row_distance=cfg["min_row_distance"],
            min_row_amplitude=cfg["min_row_amplitude"],
            hybrid_snap_tol=cfg["hybrid_snap_tol"],
            trench_len_y=cfg["trench_len_y"],
            report=record,
        )
        ov = (cfg.get("overrides") or {}).get(str(fov))
        thr_lanes = None
        if cfg.get("lane_mode") == "threshold":
            # Lanes from the y profile of the registered max projection (lane_geometry: the same code and the
            # same preview the lane review uses). The x grid comes from detection, or from these lanes when
            # detection kept no row.
            from . import lane_geometry as G
            prev = G.preview_2x(seg_stack.max(axis=0))
            yy, pp = G.profile(prev, x_centres[0] if x_centres else None, x_centres[-1] if x_centres else None, cfg["lane_pct"])
            fixed = cfg.get("lane_threshold")
            thr = float(fixed) if fixed is not None else G.relative_threshold(pp, cfg.get("lane_rel", G.REL_DEFAULT))
            thr_lanes = G.lanes(yy, pp, thr, cfg["lane_placement"], H=H)
            record["lane_mode"] = dict(threshold=thr, rel=None if fixed is not None else cfg.get("lane_rel", G.REL_DEFAULT),
                                       pct=cfg["lane_pct"], placement=cfg["lane_placement"], n_lanes=len(thr_lanes))
            if not x_centres and len(thr_lanes):
                _, x_centres, validated = detect_rows_and_period(
                    seg_stack, chip_period=cfg["chip_period"], hybrid_snap_tol=cfg["hybrid_snap_tol"],
                    trench_len_y=cfg["trench_len_y"], forced_rows=[int(c) for c in thr_lanes.centre])
                record["x_grid_from"] = "threshold lanes"
            ov = {"replace": [{"yc": int(r.centre + r["shift"]), "placement": r.placement, "mother_y": int(r.mother_y)}
                              for _, r in thr_lanes.iterrows()],
                  **({"manual": ov} if ov else {})}
        record.update(n_grid=len(x_centres), n_validated=int(np.sum(validated)),
                      x_first=int(x_centres[0]) if x_centres else None, x_last=int(x_centres[-1]) if x_centres else None)
        if not good_rows and not (ov and (ov.get("add") or ov.get("replace"))):
            record["status"] = "no_rows"; write_lane_record(cfg, fov, seg_stack, record)
            _remove_stale(cfg, fov)
            return dict(fov=fov, status="no_rows", n_trenches=0,
                        elapsed=time.time() - t0)

        # --- Optional: FISH-y-profile consensus on detected rows ---
        fish_consensus = {}
        if cfg["use_fish_row_consensus"] and cfg["fish_dir"]:
            fish_y_prof = fish_y_profile_for_fov(cfg["fish_dir"], fov)
            if fish_y_prof is not None:
                stack_max_y = seg_stack.max(axis=0)
                good_rows_after, fish_consensus = filter_rows_by_fish_consensus(
                    good_rows, stack_max_y, fish_y_prof)
                n_drop = len(good_rows) - len(good_rows_after)
                if n_drop:
                    good_rows = good_rows_after
        record["fish_consensus"] = {str(k): v for k, v in fish_consensus.items()}
        if not good_rows and not (ov and (ov.get("add") or ov.get("replace"))):
            record["status"] = "no_rows_after_fish_consensus"; write_lane_record(cfg, fov, seg_stack, record)
            _remove_stale(cfg, fov)
            return dict(fov=fov, status="no_rows_after_fish_consensus",
                        n_trenches=0, elapsed=time.time() - t0)

        # --- Per-row mother determination ---
        mother_info = determine_mother_per_row(
            good_rows, seg_stack, x_centres, validated,
            pair_max_spacing=cfg["pair_max_spacing"],
            trench_len_y=cfg["trench_len_y"])

        # --- Optional: p90 self-validation per row ---
        dropped_rows = []
        if cfg["validate_mother_signal"]:
            stack_max = seg_stack.max(axis=0)
            for yc in list(good_rows):
                mi = mother_info[yc]
                mi2 = validate_and_correct_mother(
                    stack_max, yc, mi, x_centres, validated,
                    trench_len_y=cfg["trench_len_y"],
                    back_margin=cfg["back_margin"],
                    trench_width_x=cfg["trench_width_x"],
                    min_p90=cfg["validate_min_p90"],
                    min_edge=cfg["validate_min_edge"])
                if mi2.get("dropped_reason"):
                    dropped_rows.append(dict(yc=int(yc), reason=mi2["dropped_reason"],
                                             p90_score=mi2.get("p90_score"), candidates=mi2.get("candidates")))
                    del mother_info[yc]
                else:
                    mother_info[yc] = mi2
            good_rows = [yc for yc in good_rows if yc in mother_info]
        record["rows_dropped_dim"] = dropped_rows
        # --- Lane overrides (manual review, 2026-10-02) ---
        if ov:
            manual = ov.pop("manual", None) if isinstance(ov, dict) else None
            good_rows, mother_info, log = apply_lane_overrides(good_rows, mother_info, ov)
            if thr_lanes is not None:
                for yc in good_rows:
                    mother_info[yc]["source"] = mother_info[yc]["source"].replace("override[add:", "threshold[")
                record["threshold_log"] = log
                log = []
            if manual:
                good_rows, mother_info, mlog = apply_lane_overrides(good_rows, mother_info, manual)
                log = log + mlog
            if log: record["override_log"] = log
        if not good_rows:
            record["status"] = "no_rows_after_validation"; write_lane_record(cfg, fov, seg_stack, record)
            _remove_stale(cfg, fov)
            return dict(fov=fov, status="no_rows_after_validation",
                        n_trenches=0, elapsed=time.time() - t0)

        # --- Lane record: the decision for every kept row ---
        lanes = []
        for yc in sorted(good_rows):
            mi = mother_info[yc]
            y0, y1 = crop_window(mi["mother_y"], mi["mother_side"], cfg["trench_len_y"], cfg["back_margin"])
            lanes.append(dict(yc=int(yc), pair_partner_yc=int(mi.get("pair_partner_yc", -1)), mother_y=int(mi["mother_y"]),
                              mother_side=mi["mother_side"] or "", source=mi.get("source") or "",
                              p90_score=mi.get("p90_score"), candidates=mi.get("candidates"),
                              window=[int(y0), int(y1)], off_frame=bool(y0 < 0 or y1 > H)))
        record["lanes"] = lanes
        # --- Live->FISH registration (before detect-only, so the lane review can show the FISH windows) ---
        fp = None
        if cfg.get("fish_dir") and cfg.get("lanes_dir"):
            try:
                from . import lane_geometry as G
                fp = G.fish_preview(cfg["fish_dir"], fov)
                if fp is not None:
                    np.savez_compressed(os.path.join(cfg["lanes_dir"], f"fish_preview_fov{fov}.npz"), fish_max_2x=fp)
            except Exception:
                fp = None
        dy_fish, dx_fish = float("nan"), float("nan")
        if not cfg["skip_fish_reg"] and cfg["fish_dir"]:
            from . import lane_geometry as G
            fish_bf = load_fish_bf(cfg["fish_dir"], fov, cycle=1)
            lmax = seg_stack.max(axis=0)
            dy_fish, dx_fish, record["fish_reg"] = fish_shift(
                lmax, fish_bf, G.preview_2x(lmax), fp,
                x_centres[0] if x_centres else None, x_centres[-1] if x_centres else None)
        record.update(live_to_fish_dy=dy_fish, live_to_fish_dx=dx_fish)
        if cfg.get("detect_only"):
            record["status"] = "detected"; write_lane_record(cfg, fov, seg_stack, record)
            return dict(fov=fov, status="detected", n_trenches=0, elapsed=time.time() - t0)

        # (live->FISH registration done above, before the detect-only return)

        # --- Crop and assemble ---
        crops = []
        crop_args = []
        metadata_rows = []
        global_trench_idx = 0
        for yc in good_rows:
            mi = mother_info[yc]
            for grid_idx, (xc, ok) in enumerate(zip(x_centres, validated)):
                if not ok and cfg["drop_invalidated"]:
                    continue
                crop = crop_trench_asymmetric(
                    seg_stack, mi["mother_y"], mi["mother_side"], xc,
                    cfg["trench_len_y"], cfg["back_margin"],
                    cfg["trench_width_x"])
                if crop is None:
                    continue
                crops.append(crop)
                crop_args.append((mi["mother_y"], mi["mother_side"], xc))
                metadata_rows.append(dict(
                    file_idx=fov, file_trench_idx=global_trench_idx,
                    fov=fov, row_yc=int(yc),
                    grid_idx=grid_idx, x_centre_fov=int(xc),
                    mother_y_in_fov=int(mi["mother_y"]),
                    mother_side=mi["mother_side"] or "",
                    mother_source=mi["source"] or "",
                    pair_partner_yc=int(mi["pair_partner_yc"]),
                    validated=bool(ok),
                    live_to_fish_dy=float(dy_fish),
                    live_to_fish_dx=float(dx_fish),
                    drift_max_px=float(drift_max),
                    chip_period_used=int(cfg["chip_period"]),
                ))
                global_trench_idx += 1

        n_by_row = {}
        for m in metadata_rows: n_by_row[m["row_yc"]] = n_by_row.get(m["row_yc"], 0) + 1
        for ln in record["lanes"]: ln["n_cropped"] = int(n_by_row.get(ln["yc"], 0))
        record.update(live_to_fish_dy=dy_fish, live_to_fish_dx=dx_fish)
        if not crops:
            record["status"] = "no_crops"; write_lane_record(cfg, fov, seg_stack, record)
            _remove_stale(cfg, fov)
            return dict(fov=fov, status="no_crops", n_trenches=0,
                        elapsed=time.time() - t0)
        out_arr = np.stack(crops, axis=0)

        # Further channels: the same drift correction and the same windows as the segmentation
        # channel, one stack in memory at a time. Detection never looks at them.
        extra = {}
        for ch in cfg.get("extra_channels") or []:
            st = load_fov_stack(cfg["nd2_path"], fov, ch)
            if st.shape != seg_stack.shape:
                raise ValueError(f"channel {ch!r} has shape {st.shape}, {cfg['seg_channel']!r} has {seg_stack.shape}")
            if shifts is not None:
                st = apply_intra_live_shifts(st, shifts)
            extra[ch] = np.stack([crop_trench_asymmetric(st, my, ms, xc, cfg["trench_len_y"], cfg["back_margin"],
                                                         cfg["trench_width_x"]) for my, ms, xc in crop_args], axis=0)
            del st

        # Write HDF5
        out_path = os.path.join(cfg["out_dir"],
                                f"kymograph_{fov}.hdf5")
        tmp_path = out_path + ".tmp"
        with h5py.File(tmp_path, "w") as fh:
            fh.create_dataset(cfg["seg_channel"], data=out_arr,
                              compression="gzip", compression_opts=4,
                              chunks=(1, out_arr.shape[1], out_arr.shape[2],
                                      out_arr.shape[3]))
            fh.attrs["fov"] = fov
            for ch, arr in extra.items():
                fh.create_dataset(ch, data=arr, compression="gzip", compression_opts=4,
                                  chunks=(1, arr.shape[1], arr.shape[2], arr.shape[3]))
            fh.attrs["seg_channel"] = cfg["seg_channel"]
            fh.attrs["extra_channels"] = ",".join(extra)
            fh.attrs["trench_len_y"] = cfg["trench_len_y"]
            fh.attrs["back_margin"] = cfg["back_margin"]
            fh.attrs["trench_width_x"] = cfg["trench_width_x"]
            fh.attrs["chip_period"] = cfg["chip_period"]
            fh.attrs["live_to_fish_dy"] = dy_fish
            fh.attrs["live_to_fish_dx"] = dx_fish
            fh.attrs["drift_max_px"] = drift_max
            fh.attrs["registered_intra_live"] = not cfg["skip_intra_live"]
        os.replace(tmp_path, out_path)
        record.update(status="ok", n_trenches=len(crops)); write_lane_record(cfg, fov, seg_stack, record)

        return dict(fov=fov, status="ok", n_trenches=len(crops),
                    out_path=out_path, metadata=metadata_rows,
                    drift_max=drift_max,
                    elapsed=time.time() - t0)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        record["status"] = f"error: {type(exc).__name__}: {exc}"
        try: write_lane_record(cfg, fov, seg_stack, record)
        except Exception: pass
        return dict(fov=fov, status=f"error: {type(exc).__name__}: {exc}",
                    n_trenches=0, elapsed=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nd2", required=True)
    ap.add_argument("--fish-dir", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seg-channel", default="mCherry")
    ap.add_argument("--extra-channels", default="",
                    help="comma separated further movie channels, cropped with the same windows")
    ap.add_argument("--fovs", default="0",
                    help="comma-sep FOV indices or 'all' or 'first:N'")
    ap.add_argument("--trench-len-y", type=int, default=150)
    ap.add_argument("--back-margin", type=int, default=10)
    ap.add_argument("--trench-width-x", type=int, default=13)
    ap.add_argument("--chip-period", type=int, default=15)
    ap.add_argument("--pair-max-spacing", type=int, default=250,
                    help="Max yc-distance to consider rows a pair. Bumped "
                    "from 200→250 in 2026-06-06 audit: real paired spacings "
                    "in some chips go up to ~225 px.")
    ap.add_argument("--validate-mother-signal", action="store_true",
                    default=True,
                    help="Validate (mother_y, mother_side) by p90 of "
                    "stack-max in the candidate crop. Reject the candidate "
                    "and try alternatives (symmetric fallback, label flip) "
                    "if the candidate's signal is dim or an alternative is "
                    "clearly stronger. Default ON.")
    ap.add_argument("--no-validate-mother-signal",
                    action="store_false", dest="validate_mother_signal",
                    help="Disable the p90 validation gate (use raw "
                    "determine_mother_per_row output).")
    ap.add_argument("--validate-min-p90", type=float, default=900.0,
                    help="Minimum p90 (capped at 5000) for a candidate to "
                    "be considered 'on cells'. Below this, the row is "
                    "dropped. Default 900 (≈ background+margin).")
    ap.add_argument("--validate-min-edge", type=float, default=80.0,
                    help="Minimum p90 advantage for asymmetric vs "
                    "symmetric crop. If asymmetric beats symmetric by less, "
                    "we use symmetric (cells likely fill both sides of "
                    "mother_y → middle-of-cells case).")
    ap.add_argument("--use-fish-row-consensus", action="store_true",
                    help="Cross-check live row detections against FISH "
                    "y-profile peaks (requires --fish-dir). Live-only rows "
                    "that don't appear in the FISH profile are dropped.")
    ap.add_argument("--min-row-distance", type=int, default=100)
    ap.add_argument("--min-row-amplitude", type=float, default=1500.0)
    ap.add_argument("--hybrid-snap-tol", type=int, default=4)
    ap.add_argument("--no-drop-invalidated", action="store_true",
                    help="keep empty grid positions in output (default: drop)")
    ap.add_argument("--skip-intra-live", action="store_true",
                    help="don't register frames within each FOV")
    ap.add_argument("--skip-fish-reg", action="store_true",
                    help="don't compute live→FISH transform")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--lanes-dir", default=None,
                    help="where lane records + previews go (default <out-dir>/lanes)")
    ap.add_argument("--lanes-override", default=None,
                    help="JSON {fov: {rows: {yc: {placement, mother_y}}, add: [...]}} applied after detection")
    ap.add_argument("--detect-only", action="store_true",
                    help="write lane records and previews only (no crops, no metadata)")
    ap.add_argument("--lane-mode", choices=["detect", "threshold"], default="detect",
                    help="detect: lanes from row detection + p90 validation (original); threshold: lanes from the "
                         "y profile above --lane-threshold (lane_geometry.py, same as the lane review)")
    ap.add_argument("--lane-threshold", type=float, default=None,
                    help="fixed y-profile level; default None = relative, --lane-rel x each FOV's profile range")
    ap.add_argument("--lane-rel", type=float, default=0.15)
    ap.add_argument("--lane-pct", type=float, default=97.0)
    ap.add_argument("--lane-placement", choices=["centred", "anchor"], default="anchor")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    from . import movie as _movie
    _mi = _movie.info(args.nd2)
    n_fov, T, H, W, channels = _mi["n_fov"], _mi["T"], _mi["H"], _mi["W"], _mi["channels"]
    print(f"[v2] nd2={args.nd2}  T={T}  H={H}  W={W}  n_fov={n_fov}  "
          f"channels={channels}", flush=True)

    if args.fovs == "all":
        fov_list = list(range(n_fov))
    elif args.fovs.startswith("first:"):
        n = int(args.fovs.split(":")[1])
        fov_list = list(range(min(n, n_fov)))
    else:
        fov_list = [int(x) for x in args.fovs.split(",")]
    print(f"[v2] processing {len(fov_list)} FOV(s) with workers={args.workers}",
          flush=True)

    cfg = dict(
        nd2_path=args.nd2,
        fish_dir=args.fish_dir,
        out_dir=args.out_dir,
        seg_channel=args.seg_channel,
        extra_channels=[c for c in args.extra_channels.split(",") if c],
        trench_len_y=args.trench_len_y,
        back_margin=args.back_margin,
        trench_width_x=args.trench_width_x,
        chip_period=args.chip_period,
        pair_max_spacing=args.pair_max_spacing,
        min_row_distance=args.min_row_distance,
        min_row_amplitude=args.min_row_amplitude,
        hybrid_snap_tol=args.hybrid_snap_tol,
        drop_invalidated=not args.no_drop_invalidated,
        skip_intra_live=args.skip_intra_live,
        skip_fish_reg=args.skip_fish_reg,
        validate_mother_signal=args.validate_mother_signal,
        validate_min_p90=args.validate_min_p90,
        validate_min_edge=args.validate_min_edge,
        use_fish_row_consensus=args.use_fish_row_consensus,
        lanes_dir=args.lanes_dir or os.path.join(args.out_dir, "lanes"),
        detect_only=args.detect_only,
        overrides=None,
        lane_mode=args.lane_mode, lane_threshold=args.lane_threshold, lane_rel=args.lane_rel,
        lane_pct=args.lane_pct, lane_placement=args.lane_placement,
    )
    if args.lanes_override:
        import json
        with open(args.lanes_override) as fh:
            cfg["overrides"] = {str(k): v for k, v in json.load(fh).items()}
        print(f"[v2] lane overrides for {len(cfg['overrides'])} FOV(s) from {args.lanes_override}", flush=True)

    payloads = [dict(cfg=cfg, fov=v) for v in fov_list]

    t0 = time.time()
    all_metadata = []
    done = 0
    total_t = 0
    if args.workers == 1:
        for p in payloads:
            r = process_fov(p)
            done += 1
            if r.get("metadata"):
                all_metadata.extend(r["metadata"])
                total_t += r["n_trenches"]
            print(f"[v2] {done:,}/{len(payloads):,}  fov={r['fov']}  "
                  f"status={r['status']}  n={r['n_trenches']:,}  "
                  f"drift_max={r.get('drift_max', float('nan')):.2f}px  "
                  f"elapsed={time.time()-t0:.0f}s  "
                  f"total_trenches={total_t:,}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_fov, p): p for p in payloads}
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                if r.get("metadata"):
                    all_metadata.extend(r["metadata"])
                    total_t += r["n_trenches"]
                print(f"[v2] {done:,}/{len(payloads):,}  fov={r['fov']}  "
                      f"status={r['status']}  n={r['n_trenches']:,}  "
                      f"drift_max={r.get('drift_max', float('nan')):.2f}px  "
                      f"elapsed={time.time()-t0:.0f}s  "
                      f"total_trenches={total_t:,}", flush=True)

    meta_path = os.path.join(args.out_dir, "metadata.parquet")
    if args.detect_only:
        print("\n[v2] detect-only: lane records written, metadata untouched", flush=True)
    elif all_metadata or os.path.exists(meta_path):
        df = pd.DataFrame(all_metadata)
        if os.path.exists(meta_path) and set(fov_list) != set(range(n_fov)):
            # subset run (e.g. re-extracting FOVs after lane review): replace only these FOVs' rows
            old = pd.read_parquet(meta_path)
            old = old[~old.file_idx.isin(fov_list)]
            df = pd.concat([old, df], ignore_index=True).sort_values(["file_idx", "file_trench_idx"]).reset_index(drop=True)
            print(f"\n[v2] merged {len(fov_list)} re-extracted FOV(s) into existing metadata", flush=True)
        df.to_parquet(meta_path, index=False)
        print(f"\n[v2] wrote {meta_path}  ({len(df):,} trenches)", flush=True)
    print(f"[v2] DONE.  elapsed={time.time()-t0:.0f}s  "
          f"total_trenches={total_t:,}", flush=True)


if __name__ == "__main__":
    main()

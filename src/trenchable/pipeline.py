#!/usr/bin/env python
"""
v16 — better notebook 1: position-indexed cell-feature pipeline.

Pipeline: kymograph_*.hdf5 -> watershed segmentation -> position-indexed
tracking -> per-position timeseries features -> HDF5 / parquet output.

Position-indexed tracking idea (user proposal):
  Per frame, sort detected cells by Y coordinate (closest to mother end first).
  Position 1 = mother (back of trench); position 2 = next; etc.
  Each position has a WELL-DEFINED cell at each timepoint, regardless of
  divisions. Position 1 length-over-time has classic sawtooth (grow-divide).

Mother-end auto-detection:
  Per trench, find which end (low Y or high Y) has cells with smaller Y
  standard deviation across time (i.e., the persistent cells stay put).
  That end is the mother (closed) end.

Parallelization: ProcessPoolExecutor across input HDF5 files.

Inputs
------
--kymograph-dir   /path/to/kymograph (containing kymograph_*.hdf5)
--channel         e.g. mCherry
--out-dir         output directory
--max-positions   max positions to track per trench (default 8)
--workers         number of parallel workers (default = os.cpu_count())
--n-trenches      max trenches to sample (default = all)
--mother-end      "auto" / "low" / "high"  (default auto)
--clip-frames     truncate to N frames (default = use all available)

Outputs (in out-dir)
--------------------
features.h5    one HDF5 file with:
  /X            (n_trenches, max_positions, T, n_features) float32, NaN where
                position empty at that frame
  /y_idx        (n_features,) feature names attribute
  /trench_meta  (n_trenches,) compound dtype: file_idx, file_trench_idx, flip
  /quality      per-trench quality metrics (occupancy, etc.)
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
from skimage import measure as _sk_measure
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu, gaussian
from skimage.measure import regionprops
from skimage.segmentation import watershed

warnings.filterwarnings("ignore")

# Per-cell features extracted at each (position, timepoint).
# 8 original features kept at the start for backwards-compat with v2 features.h5,
# new features (Tiers 1-3) appended at the end.
FEATURE_NAMES = [
    # Original (8) — bbox-derived sizes + basic intensity + shape
    "length", "width", "area", "mean_intensity", "max_intensity",
    "centroid_y", "eccentricity", "solidity",
    # Tier 1 extras (regionprops-free, 10)
    "centroid_x", "perimeter", "perimeter_crofton", "equivalent_diameter",
    "feret_diameter_max", "axis_major_length", "axis_minor_length",
    "orientation", "extent", "area_convex",
    # Intensity extras (2)
    "min_intensity", "std_intensity",
    # Tier 2 — derived geometry (6)
    "aspect_ratio", "compactness", "form_factor", "convexity",
    "volume_spherocyl", "surface_area_spherocyl",
    # Tier 3 — centerline-derived (9)
    "centerline_curvature_mean", "centerline_curvature_max",
    "width_mean", "width_cv", "width_taper",
    "intensity_axis_p0", "intensity_axis_p25",
    "intensity_axis_p50", "intensity_axis_p75",
    # Tier 3 — misc per-cell (3)
    "intensity_axis_p100", "n_foci", "polar_intensity_ratio",
]
N_FEATURES = len(FEATURE_NAMES)  # 38

MIN_AREA = 15
MIN_PEAK_DIST = 6
K_WIDTH = 21           # v3: samples along the centerline for the width profile
MAX_CAP_FRAC = 0.40    # v3: beyond this the cell is all pole and has no interior


def _bilinear(a, y, x):
    """`a` sampled at fractional (y, x) by bilinear interpolation, clipped to the array."""
    y = np.clip(np.asarray(y, dtype=float), 0.0, a.shape[0] - 1.0 - 1e-9)
    x = np.clip(np.asarray(x, dtype=float), 0.0, a.shape[1] - 1.0 - 1e-9)
    y0 = np.floor(y).astype(int); x0 = np.floor(x).astype(int)
    y1 = np.minimum(y0 + 1, a.shape[0] - 1); x1 = np.minimum(x0 + 1, a.shape[1] - 1)
    fy = y - y0; fx = x - x0
    return (a[y0, x0] * (1 - fy) * (1 - fx) + a[y1, x0] * fy * (1 - fx)
            + a[y0, x1] * (1 - fy) * fx + a[y1, x1] * fy * fx)

# The cell skeleton is scikit-image's medial axis (skimage 0.25.2). Two of its details are fixed here.
# medial_axis rebuilds two 512-entry lookup tables on every call (most of this stage's run time), and it
# orders pixels of equal distance and cornerness by a random permutation from an unseeded generator, so
# the skeleton, and the 10 features read from it, changed from one run to the next. _medial_axis is the
# same algorithm with the tables built once and the permutation drawn from a generator seeded with
# MEDIAL_AXIS_SEED for every cell: identical to medial_axis(image, return_distance=True,
# rng=MEDIAL_AXIS_SEED), checked cell by cell by verify_stage3.py.
from skimage.morphology import _skeletonize as _SK  # noqa: E402

MEDIAL_AXIS_SEED = 0
_MA_KEEP = np.ascontiguousarray(
    (np.arange(512) & 2 ** 4).astype(bool)
    & (np.array([ndi.label(_SK._pattern_of(k), _SK._eight_connect)[1]
                 != ndi.label(_SK._pattern_of(k & ~(2 ** 4)), _SK._eight_connect)[1] for k in range(512)])
       | np.array([np.sum(_SK._pattern_of(k)) < 3 for k in range(512)])), dtype=np.uint8)
_MA_CORNER = np.array([9 - np.sum(_SK._pattern_of(k)) for k in range(512)])


def _medial_axis(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """skimage.morphology.medial_axis(image, return_distance=True, rng=MEDIAL_AXIS_SEED)."""
    fg = image.astype(bool)
    distance = ndi.distance_transform_edt(fg)
    store = distance.copy()
    corner = _SK._table_lookup(fg, _MA_CORNER)
    i, j = np.mgrid[0:image.shape[0], 0:image.shape[1]]
    result = fg.copy()
    distance = distance[result]
    i = np.ascontiguousarray(i[result], dtype=np.intp)
    j = np.ascontiguousarray(j[result], dtype=np.intp)
    result = np.ascontiguousarray(result, np.uint8)
    tie = np.random.default_rng(MEDIAL_AXIS_SEED).permutation(np.arange(fg.sum()))
    order = np.ascontiguousarray(np.lexsort((tie, corner[fg], distance)), dtype=np.int32)
    _SK._skeletonize_loop(result, i, j, order, _MA_KEEP)
    return result.astype(bool), store


def _compute_centerline_features(mask_local: np.ndarray,
                                  intensity_local: np.ndarray) -> dict:
    """Tier 3 centerline-derived features.

    Uses the medial axis (_medial_axis: scikit-image's, ties broken with a fixed seed) to extract
    the cell skeleton, fits a cubic spline through the ordered skeleton points, and derives:
      - mean / max curvature of the centerline
      - width at 25 / 50 / 75 % along the centerline (2× distance to boundary)
      - intensity at 5 points along the centerline (axial profile)

    Returns NaNs for everything when the skeleton is too short to fit.
    """
    out = {
        "centerline_curvature_mean": np.nan,
        "centerline_curvature_max": np.nan,
        "width_mean": np.nan, "width_cv": np.nan, "width_taper": np.nan,
        "intensity_axis_p0": np.nan, "intensity_axis_p25": np.nan,
        "intensity_axis_p50": np.nan, "intensity_axis_p75": np.nan,
        "intensity_axis_p100": np.nan,
    }
    if mask_local.sum() < 20:
        return out
    # v3 fix, priority 2.1. The distance transform needs background BESIDE the cell. A mask cropped
    # to its own tight bounding box has none wherever the cell touches an edge, so the transform
    # runs ALONG the cell toward the poles instead of ACROSS its width, and the half width it
    # returns is really a half length: a synthetic 5 x 22 px cell gave width_p50 = 20.1 against a
    # true 6.0. One pixel of zero border is enough. The skeleton and distance map are cropped back
    # so every index below addresses mask_local and intensity_local unchanged.
    padded = np.pad(mask_local.astype(bool), 1, mode="constant", constant_values=False)
    try:
        skel_padded, dist_padded = _medial_axis(padded)
    except Exception:
        return out
    skel = skel_padded[1:-1, 1:-1]
    dist = dist_padded[1:-1, 1:-1]
    skel_pts = np.array(np.nonzero(skel)).T  # (N, 2) (y, x)
    if len(skel_pts) < 5:
        return out
    # Order along the dominant axis. For elongated cells this gives a
    # reasonable centerline ordering without needing graph tracing.
    ordered_along_y = mask_local.shape[0] >= mask_local.shape[1]
    if ordered_along_y:
        order = np.argsort(skel_pts[:, 0])
    else:
        order = np.argsort(skel_pts[:, 1])
    skel_pts = skel_pts[order]
    n = len(skel_pts)

    try:
        from scipy.interpolate import UnivariateSpline
        t = np.linspace(0.0, 1.0, n)
        s_smooth = max(1.0, n * 0.5)
        spl_y = UnivariateSpline(t, skel_pts[:, 0].astype(float),
                                  k=min(4, n - 1), s=s_smooth)
        spl_x = UnivariateSpline(t, skel_pts[:, 1].astype(float),
                                  k=min(4, n - 1), s=s_smooth)
        t_eval = np.linspace(0.0, 1.0, max(20, n))
        dy = spl_y.derivative()(t_eval); dx = spl_x.derivative()(t_eval)
        d2y = spl_y.derivative(2)(t_eval); d2x = spl_x.derivative(2)(t_eval)
        denom = (dx * dx + dy * dy) ** 1.5 + 1e-12
        curv = np.abs(dx * d2y - dy * d2x) / denom
        out["centerline_curvature_mean"] = float(np.mean(curv))
        out["centerline_curvature_max"] = float(np.max(curv))
    except Exception:
        pass

    # v3, 2026-11-20. THE WIDTH PROFILE, replacing width_p25/p50/p75 at the same three slots.
    #
    # What was wrong. Those three read `dist[int(y), int(x)]`, the distance transform at the NEAREST
    # SKELETON PIXEL, so each value was one step of a lattice over a 4 to 10 px half width. After
    # the stage 5 collapse their mode share was 63 to 79 per cent and no percentile rescued them,
    # which is why all three were retired as dead. The thing they were reaching for is real: in a
    # cell that is misbehaving the width is NOT the same along the body. A fitted ellipse cannot
    # express that at all, being two numbers, so the centerline is the only instrument for it.
    #
    # What this does instead. Sample the transform at K_WIDTH points along the centerline with
    # BILINEAR interpolation rather than at a pixel, and report SHAPE STATISTICS of the profile
    # rather than three of its values. A mean over 21 interpolated samples is off the lattice even
    # when every sample sits near it.
    #
    # The POLE CAPS are excluded, CAP_FRAC from each end. The medial axis runs to the ends, where
    # the transform falls away because the boundary curves round, so including the caps gives a
    # perfectly uniform rod a nonzero width_cv that GROWS as the cell shortens: the statistic would
    # be reading cell length. Interior only, it reads 0 for a uniform rod of any length.
    #
    #   width_mean   mean width over the interior, the continuous replacement for width_p50
    #   width_cv     sd / mean over the interior: how much the width varies ALONG the body
    #   width_taper  mean width of the closed-end half over the open-end half. Defined only when
    #                the skeleton was ordered along y, because the masks reach here already
    #                oriented by O.closed_low, so index 0 is the closed end; when the cell is wider
    #                than tall the ordering falls back to x and the sign would be arbitrary, so it
    #                is NaN rather than a number whose direction is unknown.
    # The cap is an ABSOLUTE arclength, not a fixed fraction. The transform falls away over roughly
    # the half width as the boundary curves round the pole, and that distance does not shrink when
    # the cell does, so a constant fraction leaves caps in short cells: measured on uniform rods of
    # width 7, a 0.15 fraction gave width_cv 0.000 at length 40 but 0.096 at 24 and 0.214 at 14, so
    # the statistic was reading cell LENGTH. The cap is therefore half the cell's own median width,
    # in skeleton indices, which are one pixel of arclength apart.
    # The medial axis BRANCHES: near a pole it throws diagonal limbs toward the corners, so several
    # skeleton pixels share one row and ordering by the long axis alone interleaves limb with spine,
    # making the sampled profile jump between them. That is what left a uniform rod with a residual
    # width_cv that grew as it shortened, and a quadratic cannot remove it because the jumping is
    # systematic rather than noise. The SPINE is taken first: one point per coordinate along the
    # ordering axis, the one furthest from the boundary, which is the true centerline by definition
    # of the medial axis. This is used for the WIDTH PROFILE only; the intensity axis features
    # continue to sample the raw skeleton exactly as before, so they are unchanged.
    _ax = 0 if ordered_along_y else 1
    _key = skel_pts[:, _ax]
    _d = dist[skel_pts[:, 0], skel_pts[:, 1]]
    _ord = np.lexsort((-_d, _key))
    _first = np.ones(len(_ord), bool)
    _first[1:] = _key[_ord][1:] != _key[_ord][:-1]
    spine_pts = skel_pts[_ord][_first]
    n_sp = len(spine_pts)
    # NOTE the separate names. An earlier draft assigned `skel_pts = spine_pts` and `n = len(...)`,
    # which silently moved the intensity axis sampling onto the spine as well: the pilot measured
    # intensity_axis_p25/p50/p75/p100 off by up to 87 per cent against old/gain while p0, which is
    # index 0 under either ordering, was exact. The comment above said the intensity features were
    # untouched and the code did not agree. They are untouched now, by construction: `skel_pts` and
    # `n` are never rebound, and everything below the width profile reads them unchanged.
    if n_sp < 7:
        return out
    w_all = 2.0 * _bilinear(dist, spine_pts[:, 0].astype(float), spine_pts[:, 1].astype(float))
    w_all = w_all[np.isfinite(w_all) & (w_all > 0)]
    if len(w_all) < 3:
        return out
    cap = float(np.median(w_all)) / 2.0
    frac = cap / max(n_sp - 1, 1)
    # A cell with no interior left is reported as NaN rather than as a number made of its own poles.
    if frac > MAX_CAP_FRAC:
        return out
    ts = np.linspace(frac, 1.0 - frac, K_WIDTH) * (n_sp - 1)
    i0 = np.floor(ts).astype(int)
    i1 = np.minimum(i0 + 1, n_sp - 1)
    fr = ts - i0
    ys = spine_pts[i0, 0] * (1.0 - fr) + spine_pts[i1, 0] * fr
    xs = spine_pts[i0, 1] * (1.0 - fr) + spine_pts[i1, 1] * fr
    w = 2.0 * _bilinear(dist, ys, xs)
    w = w[np.isfinite(w) & (w > 0)]
    if len(w) >= 7:
        mu = float(np.mean(w))
        out["width_mean"] = mu
        if mu > 0:
            # width_cv is the SYSTEMATIC variation along the body, taken from a quadratic fitted to
            # the profile rather than from the raw samples. The raw spread has an irreducible
            # digitisation floor: the medial axis of a digitised rod zigzags between pixel rows and
            # the Euclidean distance to the boundary alternates with it, so a perfectly uniform rod
            # of width 7 reads a raw cv near 0.08 and a narrower one reads more. That floor scales
            # as 1 / width, so a raw cv would report "thin cells vary more" and be confounded with
            # the very thing it sits beside. A quadratic has no freedom to follow pixel noise but
            # follows a taper (its linear term) and a bulge or a waist (its quadratic term), which
            # are the shapes this feature exists to find.
            tt = np.linspace(-1.0, 1.0, len(w))
            try:
                fit = np.polyval(np.polyfit(tt, w, 2), tt)
            except Exception:
                fit = w
            fm = float(np.mean(fit))
            out["width_cv"] = float(np.std(fit) / fm) if fm > 0 else np.nan
            if ordered_along_y:
                h = len(w) // 2
                lo, hi = float(np.mean(fit[:h])), float(np.mean(fit[-h:]))
                if hi > 0:
                    out["width_taper"] = lo / hi

    # Intensity along axis (5-point profile, small-neighbourhood mean)
    for key, q in [("intensity_axis_p0", 0.00),
                   ("intensity_axis_p25", 0.25),
                   ("intensity_axis_p50", 0.50),
                   ("intensity_axis_p75", 0.75),
                   ("intensity_axis_p100", 1.00)]:
        idx = int(round((n - 1) * q))
        y, x = int(skel_pts[idx][0]), int(skel_pts[idx][1])
        y0 = max(0, y - 1); y1 = min(intensity_local.shape[0], y + 2)
        x0 = max(0, x - 1); x1 = min(intensity_local.shape[1], x + 2)
        patch = intensity_local[y0:y1, x0:x1]
        patch_mask = mask_local[y0:y1, x0:x1].astype(bool)
        # v3 fix, priority 2.2. Pixels outside the cell are 0 in intensity_local, and averaging
        # them in depresses the measurement most at the poles, p0 and p100, where the 3 x 3 patch
        # is least contained by the cell. That coupled cell shape into 5 of the 9 reporter
        # features. The mean is now strictly over in mask pixels, and a patch with no in mask
        # pixel is left as NaN rather than reported as a dark pole.
        if patch_mask.any():
            out[key] = float(patch[patch_mask].mean())
    return out


def _count_foci(mask_local: np.ndarray, intensity_local: np.ndarray) -> int:
    """Count local intensity maxima inside the cell, above (cell_mean + std)."""
    if mask_local.sum() < 10:
        return 0
    cell_vals = intensity_local[mask_local]
    if len(cell_vals) < 5:
        return 0
    try:
        from skimage.feature import peak_local_max
        from skimage.filters import gaussian
        thr = float(cell_vals.mean() + cell_vals.std())
        smooth = gaussian(intensity_local.astype(np.float32),
                          sigma=0.8, preserve_range=True)
        labels_int = mask_local.astype(np.int32)
        coords = peak_local_max(smooth, min_distance=2,
                                 threshold_abs=thr, labels=labels_int)
        return int(len(coords))
    except Exception:
        return 0


def _polar_intensity_ratio(mask_local: np.ndarray,
                            intensity_local: np.ndarray) -> float:
    """Ratio of mean intensity in the two cell tips to mean intensity at midcell.

    The tips and middle are defined as the top-20 % / bottom-20 % / middle-20 %
    rows along the cell's long axis (Y in the local bbox view, since these
    cells are oriented vertically in mother-machine trenches).  Falls back to
    NaN when there's not enough cell pixels.
    """
    if mask_local.sum() < 20:
        return float("nan")
    rows = np.where(mask_local.any(axis=1))[0]
    if len(rows) < 10:
        return float("nan")
    span = rows.max() - rows.min() + 1
    polar_h = max(2, span // 5)
    top = rows.min() + polar_h
    bot = rows.max() - polar_h
    mid_lo = rows.min() + span // 2 - polar_h // 2
    mid_hi = mid_lo + polar_h
    top_band = (slice(rows.min(), top), slice(None))
    bot_band = (slice(bot, rows.max() + 1), slice(None))
    mid_band = (slice(mid_lo, mid_hi), slice(None))
    polar_pix = np.concatenate([
        intensity_local[top_band][mask_local[top_band]],
        intensity_local[bot_band][mask_local[bot_band]],
    ])
    mid_pix = intensity_local[mid_band][mask_local[mid_band]]
    if mid_pix.size == 0 or polar_pix.size == 0:
        return float("nan")
    mid_mean = float(mid_pix.mean())
    if mid_mean <= 0:
        return float("nan")
    return float(polar_pix.mean() / mid_mean)


def extract_cell_features(r) -> dict:
    """Extract all FEATURE_NAMES from a skimage regionprops object.
    Caller must construct rp with intensity_image so all intensity-derived
    features are populated.
    """
    mask_local = r.image                  # bool, in bbox-local coords
    intensity_local = r.image_intensity   # in bbox-local coords
    bbox = r.bbox
    L = float(r.axis_major_length)
    w = float(r.axis_minor_length)
    perim = float(r.perimeter)
    area = float(r.area)
    area_conv = float(r.area_convex) if r.area_convex > 0 else float("nan")

    # Tier 2 derivations
    aspect = L / w if w > 0 else float("nan")
    compactness = (perim * perim) / area if area > 0 else float("nan")
    form_factor = (4.0 * np.pi * area) / (perim * perim) if perim > 0 else float("nan")
    # v3 fix, priority 2.3. This read `area / area_conv`, which IS solidity, so the roster carried
    # the same number under two names and one of the 38 features measured nothing new. Convexity is
    # a perimeter ratio: the convex hull's perimeter over the cell's own. It is 1.0 for a convex
    # cell and falls as the contour indents or bends, independently of how much area the hull adds.
    try:
        perim_conv = float(_sk_measure.perimeter(r.image_convex))
    except Exception:
        perim_conv = float("nan")
    convexity = (perim_conv / perim) if (perim > 0 and perim_conv == perim_conv) else float("nan")
    if L > w > 0:
        vol_sc = np.pi * ((w * w) * (L - w) / 4.0 + (w ** 3) / 6.0)
    else:
        vol_sc = (4.0 / 3.0) * np.pi * (max(w, L) / 2.0) ** 3
    sa_sc = np.pi * w * L

    feats = {
        # Original
        "length": float(bbox[2] - bbox[0]),
        "width":  float(bbox[3] - bbox[1]),
        "area": area,
        "mean_intensity": float(r.intensity_mean),
        "max_intensity":  float(r.intensity_max),
        "centroid_y": float(r.centroid[0]),
        "eccentricity": float(r.eccentricity),
        "solidity":     float(r.solidity),
        # Tier 1 extras
        "centroid_x": float(r.centroid[1]),
        "perimeter": perim,
        "perimeter_crofton": float(r.perimeter_crofton),
        "equivalent_diameter": float(r.equivalent_diameter_area),
        "feret_diameter_max": float(r.feret_diameter_max),
        "axis_major_length": L,
        "axis_minor_length": w,
        "orientation": float(r.orientation),
        "extent": float(r.extent),
        "area_convex": area_conv if area_conv == area_conv else float("nan"),
        # Intensity extras
        "min_intensity": float(r.intensity_min),
        "std_intensity": float(intensity_local[mask_local].std()) if mask_local.any() else float("nan"),
        # Tier 2 derived
        "aspect_ratio": aspect,
        "compactness": compactness,
        "form_factor": form_factor,
        "convexity": convexity,
        "volume_spherocyl": float(vol_sc),
        "surface_area_spherocyl": float(sa_sc),
    }
    # Tier 3 — centerline-based
    feats.update(_compute_centerline_features(mask_local, intensity_local))
    feats["n_foci"] = _count_foci(mask_local, intensity_local)
    feats["polar_intensity_ratio"] = _polar_intensity_ratio(mask_local, intensity_local)
    return feats


def segment_frame(frame: np.ndarray) -> list[dict]:
    """Watershed segmentation: Otsu mask + distance-transform + local-maxima
    seeds + watershed. Returns list of cell-dicts with all FEATURE_NAMES."""
    if frame.max() <= frame.min() + 1:
        return []
    smoothed = gaussian(frame, sigma=0.8, preserve_range=True)
    try:
        thr = threshold_otsu(smoothed)
    except Exception:
        thr = smoothed.mean()
    mask = smoothed > thr
    if mask.sum() < MIN_AREA:
        return []
    dist = ndi.distance_transform_edt(mask)
    coords = peak_local_max(dist, min_distance=MIN_PEAK_DIST, labels=mask)
    if len(coords) == 0:
        labelled = mask.astype(np.int32)
    else:
        markers = np.zeros_like(mask, dtype=np.int32)
        for i, (y, x) in enumerate(coords, start=1):
            markers[y, x] = i
        labelled = watershed(-dist, markers, mask=mask)
    out = []
    for r in regionprops(labelled, intensity_image=frame):
        if r.area < MIN_AREA:
            continue
        out.append(extract_cell_features(r))
    return out


_CP_MODELS = {}
def _cellpose_model(model_type="cyto3", device="cuda"):
    """Lazy-load cellpose model (one cached per type per worker process)."""
    global _CP_MODELS
    if model_type not in _CP_MODELS:
        from cellpose import models, core
        use_gpu = core.use_gpu() if device == "cuda" else False
        _CP_MODELS[model_type] = models.CellposeModel(
            gpu=use_gpu, model_type=model_type)
    return _CP_MODELS[model_type]


def segment_frame_cellpose(frame: np.ndarray, diam: float = 8.0,
                           model_type: str = "cyto3") -> list[dict]:
    """Cellpose segmentation. `model_type` can be any cellpose 3 model:
        cyto3 (general)
        bact_fluor_cp3 (best for bacterial fluorescence, recommended for mCherry)
        bact_phase_cp3 (bacterial phase contrast)
        deepbacs_cp3, cyto2, etc.
    diam=0 uses cellpose's auto-diameter (recommended for bact_fluor_cp3)."""
    if frame.max() <= frame.min() + 1:
        return []
    model = _cellpose_model(model_type)
    # robust normalization
    lo, hi = np.percentile(frame, [1, 99])
    norm = np.clip((frame.astype(np.float32) - lo) / (hi - lo + 1e-6), 0, 1)
    masks, *_ = model.eval(norm, diameter=diam, channels=[0, 0])
    out = []
    for r in regionprops(masks, intensity_image=frame):
        if r.area < MIN_AREA:
            continue
        out.append(extract_cell_features(r))
    return out


def detect_mother_end(per_frame_cells: list[list[dict]], H: int) -> str:
    """Legacy: returns 'low' if the per-frame cells' min-Y is more stable
    than their max-Y. Fragile when cellpose occasionally misses the mother
    cell, because then max-Y becomes unstable for the wrong reason.
    Prefer `detect_mother_end_from_traj` whenever the raw trench movie is
    available — it uses intensity directly and ignores segmentation."""
    min_ys = []; max_ys = []
    for cells in per_frame_cells:
        if not cells:
            continue
        ys = [c["centroid_y"] for c in cells]
        min_ys.append(min(ys)); max_ys.append(max(ys))
    if len(min_ys) < 3:
        return "low"
    return "low" if np.std(min_ys) < np.std(max_ys) else "high"


def detect_mother_end_from_traj(traj: np.ndarray, end_window: int = 15,
                                bg_quantile: float = 0.2,
                                bright_mult: float = 1.5) -> str:
    """Intensity-based mother-end detection.

    The mother sits at the closed end of the trench, against the PDMS wall.
    Beyond the wall is the dark gap (zero-persistence rows). Inside the
    trench, cells fill the bright zone. The mother is the cell at the bright
    edge ADJACENT to the dark gap.

    Returns 'low' if the dark gap is at low Y (mother also at low Y of the
    bright zone), 'high' if the dark gap is at high Y (mother at high Y).
    """
    bg = float(np.quantile(traj, bg_quantile))
    thr = max(bg * bright_mult, bg + 5.0)
    persistence = (traj.max(axis=2) > thr).mean(axis=0)
    low_p = float(persistence[:end_window].mean())
    high_p = float(persistence[-end_window:].mean())
    # Whichever end is dim (= dark gap) anchors the mother just inside it.
    return "high" if low_p > high_p else "low"


def assign_positions(cells: list[dict], mother_end: str,
                     max_positions: int) -> list[dict | None]:
    """Sort cells by Y from mother end; return up to max_positions cells.
    Slot i is None if position not occupied that frame."""
    if not cells:
        return [None] * max_positions
    if mother_end == "low":
        sorted_cells = sorted(cells, key=lambda c: c["centroid_y"])
    else:
        sorted_cells = sorted(cells, key=lambda c: -c["centroid_y"])
    out = [None] * max_positions
    for i, c in enumerate(sorted_cells[:max_positions]):
        out[i] = c
    return out


def extract_trench(traj: np.ndarray, max_positions: int,
                   mother_end: str = "auto",
                   segmenter: str = "watershed",
                   cellpose_diam: float = 8.0,
                   cellpose_model: str = "cyto3") -> tuple[np.ndarray, dict]:
    """Process a single trench movie (T, H, W).
    Returns:
        X   (max_positions, T, N_FEATURES) float32, NaN where empty.
        quality_metrics dict.
    """
    T, H, W = traj.shape
    if segmenter == "cellpose":
        per_frame = [segment_frame_cellpose(traj[t].astype(np.float32),
                                            diam=cellpose_diam,
                                            model_type=cellpose_model)
                     for t in range(T)]
    else:
        per_frame = [segment_frame(traj[t].astype(np.float32)) for t in range(T)]
    if mother_end == "auto":
        # Intensity-based detection (robust to missed cells).
        mother_end_chosen = detect_mother_end_from_traj(traj)
    else:
        mother_end_chosen = mother_end
    X = np.full((max_positions, T, N_FEATURES), np.nan, dtype=np.float32)
    for t in range(T):
        slots = assign_positions(per_frame[t], mother_end_chosen, max_positions)
        for p, c in enumerate(slots):
            if c is None:
                continue
            for fi, fname in enumerate(FEATURE_NAMES):
                X[p, t, fi] = c[fname]
    occupancy = np.isnan(X[:, :, 0]).sum(axis=1)        # (max_positions,)
    occupancy = 1.0 - occupancy / T
    n_cells_per_frame = np.array([len(per_frame[t]) for t in range(T)])
    quality = dict(
        mother_end=mother_end_chosen,
        median_n_cells=float(np.median(n_cells_per_frame)),
        max_n_cells=int(n_cells_per_frame.max()),
        frames_with_cells=int((n_cells_per_frame > 0).sum()),
        position_occupancy=occupancy,
    )
    return X, quality


def _worker(payload):
    """Worker processes one HDF5 file → return (file_indices, X_array, qualities)."""
    cfg = payload["cfg"]
    file_path = payload["file_path"]
    trench_indices = payload["trench_indices"]    # which trenches in this file to process
    Tn = cfg["T"]
    max_positions = cfg["max_positions"]
    mother_end = cfg["mother_end"]
    channel = cfg["channel"]
    segmenter = cfg.get("segmenter", "watershed")
    cellpose_diam = cfg.get("cellpose_diam", 8.0)
    cellpose_model = cfg.get("cellpose_model", "cyto3")
    flip_per_trench = payload["flip_per_trench"]  # bool array of same length

    out_X = np.full((len(trench_indices), max_positions, Tn, N_FEATURES),
                    np.nan, dtype=np.float32)
    out_quality = []
    with h5py.File(file_path, "r") as h:
        dset = h[channel]
        for i, fti in enumerate(trench_indices):
            traj = dset[int(fti)].astype(np.uint16)
            if traj.shape[0] < Tn:
                continue                               # too few frames
            traj = traj[:Tn]
            if flip_per_trench[i]:
                traj = traj[:, ::-1, ::-1].copy()
            X, q = extract_trench(traj, max_positions, mother_end=mother_end,
                                  segmenter=segmenter, cellpose_diam=cellpose_diam,
                                  cellpose_model=cellpose_model)
            out_X[i] = X
            out_quality.append(q)
    return trench_indices, out_X, out_quality


def auto_T(kymograph_dir: str, channel: str) -> int:
    """Read one HDF5 to detect timeseries length."""
    fs = sorted(glob.glob(os.path.join(kymograph_dir, "kymograph_*.hdf5")))
    if not fs:
        raise FileNotFoundError(f"No kymograph_*.hdf5 in {kymograph_dir}")
    with h5py.File(fs[0], "r") as h:
        d = h[channel]
        return int(d.shape[1])


def list_files_and_trenches(kymograph_dir: str, channel: str,
                            n_trenches: int | None = None,
                            seed: int = 0) -> pd.DataFrame:
    """Enumerate every (file_idx, file_trench_idx). If n_trenches set, subsample."""
    rows = []
    for p in sorted(glob.glob(os.path.join(kymograph_dir, "kymograph_*.hdf5"))):
        base = os.path.basename(p)[len("kymograph_"):-len(".hdf5")]
        if not base.isdigit():
            continue
        file_idx = int(base)
        with h5py.File(p, "r") as h:
            if channel not in h:
                continue
            n_t = h[channel].shape[0]
        for fti in range(n_t):
            rows.append((file_idx, fti, p))
    df = pd.DataFrame(rows, columns=["file_idx", "file_trench_idx", "path"])
    if n_trenches is not None and len(df) > n_trenches:
        df = df.sample(n_trenches, random_state=seed).reset_index(drop=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kymograph-dir", required=True)
    ap.add_argument("--channel", default="mCherry")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-positions", type=int, default=8)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-trenches", type=int, default=None)
    ap.add_argument("--mother-end", choices=["auto", "low", "high"], default="auto")
    ap.add_argument("--clip-frames", type=int, default=None,
                    help="truncate timeseries to this many frames")
    ap.add_argument("--flip-parquet", default=None,
                    help="optional parquet with columns (file_idx, file_trench_idx, flip) "
                    "for per-trench flip; default no flipping")
    ap.add_argument("--segmenter", choices=["watershed", "cellpose"], default="watershed",
                    help="watershed (fast, decent) or cellpose (slower, clean sawtooth)")
    ap.add_argument("--cellpose-diam", type=float, default=8.0,
                    help="cellpose diameter (0 = auto, recommended for bact_fluor_cp3)")
    ap.add_argument("--cellpose-model", default="cyto3",
                    help="cellpose model: cyto3, bact_fluor_cp3 (best for bact fluor), "
                    "bact_phase_cp3, deepbacs_cp3, etc.")
    ap.add_argument("--include-parquet", default=None,
                    help="optional parquet with columns "
                    "(file_idx, file_trench_idx); restrict processing to "
                    "ONLY trenches in this list.  Used for maxP pre-filtering "
                    "and for multi-GPU sharding.")
    ap.add_argument("--shard", type=int, default=0,
                    help="0-indexed shard id (combined with --n-shards "
                    "for multi-GPU runs).")
    ap.add_argument("--n-shards", type=int, default=1,
                    help="Number of shards to split the trench list into "
                    "(each shard processed by one GPU instance).")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[v16] kymograph_dir={args.kymograph_dir}  channel={args.channel}", flush=True)
    print(f"[v16] out={args.out_dir}  max_pos={args.max_positions}  "
          f"workers={args.workers}  mother_end={args.mother_end}", flush=True)

    Tdet = auto_T(args.kymograph_dir, args.channel)
    Tn = args.clip_frames or Tdet
    print(f"[v16] detected T={Tdet}, using T={Tn}", flush=True)

    df = list_files_and_trenches(args.kymograph_dir, args.channel,
                                 args.n_trenches, args.seed)
    print(f"[v16] {len(df):,} trenches across {df['file_idx'].nunique():,} files",
          flush=True)
    if args.include_parquet:
        keep = pd.read_parquet(args.include_parquet)[["file_idx",
                                                       "file_trench_idx"]]
        before = len(df)
        df = df.merge(keep, on=["file_idx", "file_trench_idx"], how="inner")
        print(f"[v16] --include-parquet filtered {before:,} -> {len(df):,} "
              f"trenches", flush=True)
    if args.n_shards > 1:
        # Deterministic shard: take the args.shard-th of n_shards.
        # Sort first so shards are reproducible irrespective of merge order.
        df = df.sort_values(["file_idx", "file_trench_idx"]).reset_index(drop=True)
        df = df[df.index % args.n_shards == args.shard].reset_index(drop=True)
        print(f"[v16] shard {args.shard+1}/{args.n_shards}: "
              f"{len(df):,} trenches", flush=True)
    if args.flip_parquet:
        flip_df = pd.read_parquet(args.flip_parquet)
        df = df.merge(flip_df, on=["file_idx", "file_trench_idx"], how="left")
        df["flip"] = df["flip"].fillna(False).astype(bool)
    else:
        df["flip"] = False

    cfg = dict(T=Tn, max_positions=args.max_positions,
               mother_end=args.mother_end, channel=args.channel,
               segmenter=args.segmenter, cellpose_diam=args.cellpose_diam,
               cellpose_model=args.cellpose_model)
    if args.segmenter == "cellpose":
        print(f"[v16] cellpose with {args.workers} GPU-sharing worker(s). "
              f"L40S has ~46 GB; each cellpose model is ~30 MB so multi-worker "
              f"scales until GPU compute saturates.", flush=True)

    # Chunk work by trench rather than by file, so a single FOV still
    # parallelises across workers.  Each worker payload contains up to
    # WORK_CHUNK trenches (per file_path).
    WORK_CHUNK = 200
    payloads = []
    for path, grp in df.groupby("path"):
        ftidx = grp["file_trench_idx"].astype(int).to_numpy()
        flips = grp["flip"].astype(bool).to_numpy()
        rords = grp.index.to_numpy()
        for start in range(0, len(ftidx), WORK_CHUNK):
            sl = slice(start, start + WORK_CHUNK)
            payloads.append(dict(
                cfg=cfg,
                file_path=path,
                trench_indices=ftidx[sl],
                flip_per_trench=flips[sl],
                row_order=rords[sl],
            ))

    X_all = np.full((len(df), args.max_positions, Tn, N_FEATURES),
                    np.nan, dtype=np.float32)
    q_records = [None] * len(df)
    t0 = time.time(); done_chunks = 0; CHUNK = 64
    print(f"[v16] processing {len(payloads):,} chunks", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i in range(0, len(payloads), CHUNK):
            fut_to_payload = {ex.submit(_worker, p): p for p in payloads[i:i + CHUNK]}
            for fut in as_completed(fut_to_payload):
                p = fut_to_payload[fut]
                try:
                    ti, X_arr, q_list = fut.result()
                except Exception as exc:
                    print(f"[v16] CHUNK FAILED: {type(exc).__name__}: {exc}",
                          flush=True)
                    import traceback; traceback.print_exc()
                    continue
                for j, (row_idx, q) in enumerate(zip(p["row_order"], q_list)):
                    X_all[row_idx] = X_arr[j]
                    q_records[row_idx] = q
                done_chunks += 1
                # Always log every chunk (was every 16 — too sparse for
                # single-FOV runs that only have ~10 chunks total).
                print(f"[v16] {done_chunks:,}/{len(payloads):,} chunks  "
                      f"elapsed={time.time()-t0:.0f}s", flush=True)

    # write HDF5
    out_h5 = os.path.join(args.out_dir, "features.h5")
    with h5py.File(out_h5, "w") as fh:
        ds = fh.create_dataset("X", data=X_all, compression="gzip", compression_opts=4)
        ds.attrs["features"] = np.array(FEATURE_NAMES, dtype="S32")
        ds.attrs["dims"] = "(n_trenches, max_positions, T, n_features)"
        # trench metadata
        meta = df[["file_idx", "file_trench_idx", "flip"]].to_records(index=False)
        fh.create_dataset("trench_meta", data=meta)
        # qualities
        mother_ends = np.array([q["mother_end"] if q else "" for q in q_records], dtype="S6")
        median_n_cells = np.array([q["median_n_cells"] if q else np.nan
                                    for q in q_records], dtype=np.float32)
        occupancy = np.array([q["position_occupancy"] if q else
                              np.full(args.max_positions, np.nan, dtype=np.float32)
                              for q in q_records], dtype=np.float32)
        fh.create_dataset("mother_end", data=mother_ends)
        fh.create_dataset("median_n_cells", data=median_n_cells)
        fh.create_dataset("position_occupancy", data=occupancy)

    # also write a sidecar parquet
    out_pq = os.path.join(args.out_dir, "trenches.parquet")
    df.drop(columns=["path"]).to_parquet(out_pq, index=False)

    # summary
    n_processed = sum(1 for q in q_records if q is not None)
    avg_n_cells = np.nanmean([q["median_n_cells"] for q in q_records if q])
    pos_occ = np.nanmean(occupancy, axis=0)
    print(f"\n[v16] DONE. Processed {n_processed:,}/{len(df):,} trenches; "
          f"elapsed={time.time()-t0:.0f}s", flush=True)
    print(f"[v16] median cells/trench: {avg_n_cells:.1f}", flush=True)
    print(f"[v16] position-occupancy mean across trenches:")
    for p in range(args.max_positions):
        print(f"        pos {p+1}: {pos_occ[p]*100:.1f}% of frames occupied")
    print(f"[v16] wrote {out_h5}  and  {out_pq}")


if __name__ == "__main__":
    main()

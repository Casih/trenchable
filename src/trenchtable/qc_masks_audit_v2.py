#!/usr/bin/env python
"""Mask QC v2 — flags suspect-segmentation FRAMES rather than judging cells.

Primary signal: intensity-vs-mask mismatch.  For each (trench, frame) we
compute a per-y line profile (mean over x) and ask: are there bright rows
that no cell mask covers?  If so, cellpose probably missed something that
was visibly there.

Secondary signal: mother-edge displacement.  For each frame we record the
y-pixel of the outermost mask-covered row at the trench's closed end.  Big
frame-to-frame jumps mean the cell that was the "topmost" cell is gone
(usually the mother) — almost always a missed seg in mother-machine data
because mothers don't move.

The closed end is decided lane by lane (common/orientation.py): stage 1 writes
anchored lanes with it at low y, and lanes cut as centred windows keep the
field's orientation, so for those the lane's cells decide (the cell against the
closed end is the one that holds still), checked against the alternation of
rows down the field.  Every end-dependent metric is measured at both crop ends
and the closed end's value kept.  `closed_end` ('low' or 'high', crop
coordinates) is written per trench; stage 3 and the lineage stage count
positions from it.

Informational only (recorded, never used to flag): n_cells per frame,
total mask area per frame.  Filamentation / legitimate cell loss /
unusual counts are NOT flagged.

Outputs:
  <out_dir>/qc_per_trench_v2.parquet     per-trench rollups
  <out_dir>/scorecard_v2.png             distributions of all metrics
  <out_dir>/flagged/<metric>_worst.png   gallery of N worst trenches
  <out_dir>/flagged/<metric>_mid.png     gallery of N borderline trenches
"""
from __future__ import annotations
import argparse, glob, os, time, warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import sys
import h5py, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from . import orientation as O  # noqa: E402
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# --------------------------------------------------------------------------
# Per-FOV worker
# --------------------------------------------------------------------------

def per_fov_metrics_v2(args):
    """For one FOV, compute per-trench v2 QC metrics."""
    masks_path, kymo_path, channel = args
    with h5py.File(masks_path, "r") as mh:
        masks = mh["masks"][:]                          # (n, T, H, W)
        trench_idx = mh["trench_idx"][:]
        flips = mh["flip"][:]
        file_idx = int(mh.attrs["file_idx"])
        T = int(mh.attrs["T"])
    n, T_m, H, W = masks.shape

    rows = []
    with h5py.File(kymo_path, "r") as kh:
        dset = kh[channel]
        for i in range(n):
            fti = int(trench_idx[i])
            traj = dset[fti, :T_m].astype(np.float32)        # (T, H, W)
            if flips[i]:
                traj = traj[:, ::-1, ::-1].copy()
            m_t = masks[i]                                   # (T, H, W)

            # Per-trench brightness threshold for "bright row" identification.
            # Robust: 30th percentile = background floor, 98th = bright pixels.
            bg = float(np.percentile(traj, 30))
            peak = float(np.percentile(traj, 98))
            bright_thresh = bg + 0.4 * (peak - bg)

            unmasked_frac = np.zeros(T_m)
            n_cells = np.zeros(T_m, dtype=np.int32)
            tot_area = np.zeros(T_m, dtype=np.int32)

            for t in range(T_m):
                prof = traj[t].mean(axis=1)                  # (H,) y-profile
                mask_y = (m_t[t] > 0).any(axis=1)            # which y have any mask
                bright_y = prof > bright_thresh
                unmasked_bright = bright_y & (~mask_y)
                # Weight by intensity so a one-row blip doesn't trigger.
                total_bright_int = float(prof[bright_y].sum()) if bright_y.any() else 0.0
                unmasked_int = float(prof[unmasked_bright].sum()) if unmasked_bright.any() else 0.0
                unmasked_frac[t] = unmasked_int / max(total_bright_int, 1e-6)

                lbls = np.unique(m_t[t])
                n_cells[t] = len(lbls) - (1 if 0 in lbls else 0)
                tot_area[t] = int((m_t[t] > 0).sum())

            # End rows at BOTH crop ends: their stability (which end is closed), their jumps (the
            # mother edge statistic, kept for the closed end once it is decided) and how often cells
            # reach the crop edge.  Jumps: small (≤5 px) are normal mother growth/division wiggle;
            # >15 px is a missed-mother signature.
            ends = O.trench_record(m_t)

            # Cell-count dip-with-recovery: detect frames where n_cells dropped
            # below the pre-drop level AND recovered to it within ±5 frames.
            # Matches user-specified pattern: 3-2-3 or 3-1-3 flagged; 3-4-3
            # (division) and 3-3-2-2-2 (sustained loss) NOT flagged.
            max_gap = 5
            n_dip_flag = np.zeros(T_m, dtype=bool)
            n_dip_depth = np.zeros(T_m, dtype=np.int32)
            for tt in range(1, T_m):
                prev_max = int(n_cells[max(0, tt - max_gap):tt].max())
                if n_cells[tt] >= prev_max:
                    continue
                future = n_cells[tt + 1:tt + 1 + max_gap]
                if len(future) and int(future.max()) >= prev_max:
                    n_dip_flag[tt] = True
                    n_dip_depth[tt] = prev_max - int(n_cells[tt])
            n_dip_frames = int(n_dip_flag.sum())
            max_dip_depth = int(n_dip_depth.max())

            # Sharpness / focus: brightness-normalized Tenengrad, median over
            # frames.  High = crisp cell edges (in focus); low = diffuse haze
            # (out of focus, unsegmentable).  The categorical verdict is assigned
            # in main() via assign_verdict() so the focus cutoff is a single CLI
            # knob (rule B: out-of-focus is the primary drop criterion).
            gy = np.diff(traj, axis=1)
            gx = np.diff(traj, axis=2)
            sharp = (gx[:, :-1, :] ** 2 + gy[:, :, :-1] ** 2).mean(axis=(1, 2))
            mu2 = traj.mean(axis=(1, 2)) ** 2 + 1e-6
            focus_score = float(np.median(sharp / mu2))

            rows.append(dict(
                file_idx=file_idx,
                file_trench_idx=fti,
                T=T_m,
                # --- PRIMARY: intensity-vs-mask mismatch ---
                n_frames_high_unmasked=int((unmasked_frac > 0.15).sum()),
                n_frames_med_unmasked=int((unmasked_frac > 0.08).sum()),
                max_unmasked_frac=float(unmasked_frac.max()),
                # --- both crop ends: stability, jumps, cells at the crop edge ---
                **ends,
                # --- PRIMARY: cell-count dip-with-recovery (NEW v3) ---
                n_dip_frames=n_dip_frames,
                max_dip_depth=max_dip_depth,
                # --- FOCUS / SHARPNESS (rule-B primary drop) ---
                focus_score=focus_score,
                # --- INFORMATIONAL ---
                med_n_cells=float(np.median(n_cells)),
                min_n_cells=int(n_cells.min()),
                max_n_cells=int(n_cells.max()),
                med_total_area=float(np.median(tot_area)),
            ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Gallery: render per-trench panels for spot-check
# --------------------------------------------------------------------------

def stitch(arr):
    """(T, H, W) -> (H, T*W).  Used for both kymograph and mask label arrays."""
    T, H, W = arr.shape
    return arr.transpose(1, 0, 2).reshape(H, T * W)


def render_trench_panel(ax_kymo, ax_mask, ax_curve, ax_profiles,
                        traj, m_t, mother_end_label, unmasked_frac, title,
                        bright_thresh, flagged_frames=None):
    """Render one trench's diagnostic.  Trench is flipped on display so mother
    always appears at the TOP of every kymograph and profile panel, regardless
    of mother_end label.  `flagged_frames` is a sequence of frame indices to
    highlight with dashed yellow overlays on the kymograph and mask."""
    if flagged_frames is None:
        flagged_frames = []
    # Display-flip so mother is always at top.
    if mother_end_label == "high":
        traj = traj[:, ::-1, :]
        m_t = m_t[:, ::-1, :]
    T, H, W = traj.shape

    def _add_flag_overlay(ax):
        for t in flagged_frames:
            rect = Rectangle((t * W - 0.5, -0.5), W, H, linewidth=1.4,
                             edgecolor="yellow", linestyle="--",
                             facecolor="none", alpha=0.95)
            ax.add_patch(rect)

    # 1. kymograph stitched (mother at top).
    traj_st = stitch(traj.astype(np.float32))
    lo, hi = np.percentile(traj_st, [1, 99.5])
    ax_kymo.imshow(traj_st, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
    _add_flag_overlay(ax_kymo)
    ax_kymo.text(0.005, 0.95,
                 "raw kymograph (mother end at TOP)  —  yellow dashed = flagged frame",
                 transform=ax_kymo.transAxes, fontsize=8, color="white",
                 va="top", ha="left",
                 bbox=dict(facecolor="black", alpha=0.55, pad=2, edgecolor="none"))
    ax_kymo.set_xticks([]); ax_kymo.set_ylabel("y", fontsize=8)

    # 2. mask overlay (same orientation).
    m_st = stitch(m_t)
    norm = np.clip((traj_st - lo) / (hi - lo + 1e-6), 0, 1)
    rgb = np.stack([norm, norm, norm], axis=-1)
    cell = m_st > 0
    rgb[cell, 0] = rgb[cell, 0] * 0.55 + 0.45
    rgb[cell, 1] = rgb[cell, 1] * 0.55
    rgb[cell, 2] = rgb[cell, 2] * 0.55
    ax_mask.imshow(rgb, aspect="auto")
    _add_flag_overlay(ax_mask)
    ax_mask.text(0.005, 0.95, "cellpose masks (red fill)",
                 transform=ax_mask.transAxes, fontsize=8, color="white",
                 va="top", ha="left",
                 bbox=dict(facecolor="black", alpha=0.55, pad=2, edgecolor="none"))
    ax_mask.set_xticks([]); ax_mask.set_ylabel("y", fontsize=8)

    # 3. per-frame intensity-vs-mask curve, flagged frames shaded yellow.
    ax_curve.plot(unmasked_frac, "k-", linewidth=1.0)
    ax_curve.axhline(0.15, color="red", linestyle="--", linewidth=0.7,
                     label="flag thr (0.15)")
    ax_curve.axhline(0.08, color="orange", linestyle=":", linewidth=0.7,
                     label="watch (0.08)")
    for f in flagged_frames:
        ax_curve.axvspan(f - 0.5, f + 0.5, color="yellow", alpha=0.30,
                         edgecolor="gold", linewidth=1.0, linestyle="--")
    ax_curve.set_ylim(-0.02, max(0.5, float(unmasked_frac.max()) * 1.1))
    ax_curve.set_xlim(-0.5, T - 0.5)
    ax_curve.set_xlabel("frame", fontsize=8)
    ax_curve.set_ylabel("unmasked-bright frac", fontsize=8)
    ax_curve.text(0.005, 0.97, "intensity-vs-mask mismatch per frame",
                  transform=ax_curve.transAxes, fontsize=7.5, va="top", ha="left",
                  bbox=dict(facecolor="white", alpha=0.85, pad=1.5,
                            edgecolor="none"))
    ax_curve.legend(fontsize=6.5, loc="upper right", framealpha=0.9)
    ax_curve.tick_params(labelsize=7)

    # 4. line-profile snapshots: 3 frames, preferring flagged ones.
    pick = []
    if len(flagged_frames):
        pick.extend(list(flagged_frames[:2]))
    target_n = len(ax_profiles)
    for c in np.linspace(0, T - 1, target_n + 2, dtype=int):
        if c not in pick and len(pick) < target_n:
            pick.append(int(c))
    pick = sorted(pick[:target_n])
    for k, (ax, t) in enumerate(zip(ax_profiles, pick)):
        prof = traj[t].mean(axis=1)
        ax.plot(prof, range(len(prof)), "k-", linewidth=1.0, label="intensity")
        ax.axvline(bright_thresh, color="gray", linestyle=":", linewidth=0.7,
                   label=f"bright thr")
        for lbl in np.unique(m_t[t]):
            if lbl == 0: continue
            ys, _ = np.where(m_t[t] == lbl)
            if not len(ys): continue
            ax.axhline(float(ys.mean()), color="red", linewidth=0.8, alpha=0.7)
        ax.invert_yaxis()
        is_flagged = unmasked_frac[t] > 0.15
        ax.set_title(f"t={t}  um={unmasked_frac[t]:.2f}"
                     f"{'  *FLAG*' if is_flagged else ''}",
                     fontsize=8,
                     color="red" if is_flagged else "black")
        ax.set_xlabel("x-mean intensity", fontsize=7)
        if k == 0:
            ax.set_ylabel("y (mother top)", fontsize=7)
            ax.legend(fontsize=6, loc="lower right", framealpha=0.85)
        ax.tick_params(labelsize=6)


def render_gallery(picks: pd.DataFrame, masks_dir: str, kymo_dir: str,
                   channel: str, out_path: str, title: str):
    """Render a multi-trench gallery PNG.  picks is a dataframe with one row
    per trench to render; needs columns file_idx, file_trench_idx, closed_end,
    n_frames_high_unmasked, max_unmasked_frac, mother_edge_max_jump."""
    n = len(picks)
    # Each trench gets: 2 tall rows (kymo, mask) + 1 short row (curve + profiles).
    # Heights generous so y dimension of the kymograph is readable.
    fig = plt.figure(figsize=(20, 7.2 * n))
    gs = fig.add_gridspec(n, 1, hspace=0.42)
    for i, (_, r) in enumerate(picks.iterrows()):
        sub = gs[i, 0].subgridspec(3, 4,
                                   height_ratios=[2.4, 2.4, 2.0],
                                   hspace=0.32, wspace=0.32)
        ax_kymo = fig.add_subplot(sub[0, :])
        ax_mask = fig.add_subplot(sub[1, :])
        ax_curve = fig.add_subplot(sub[2, 0])
        ax_p1 = fig.add_subplot(sub[2, 1])
        ax_p2 = fig.add_subplot(sub[2, 2])
        ax_p3 = fig.add_subplot(sub[2, 3])
        ax_profiles = [ax_p1, ax_p2, ax_p3]

        fov = int(r["file_idx"]); fti = int(r["file_trench_idx"])
        mp = os.path.join(masks_dir, f"masks_{fov}.h5")
        kp = os.path.join(kymo_dir, f"kymograph_{fov}.hdf5")
        with h5py.File(mp, "r") as mh:
            # find row in mask file matching fti
            t_idx = mh["trench_idx"][:]
            ri = int(np.where(t_idx == fti)[0][0])
            traj_flip = bool(mh["flip"][ri])
            me_label = r.get("closed_end", "") or "low"
            m_t = mh["masks"][ri]
            T = int(mh.attrs["T"])
        with h5py.File(kp, "r") as kh:
            traj = kh[channel][fti, :T].astype(np.float32)
        if traj_flip:
            traj = traj[:, ::-1, ::-1]
        # Recompute the per-frame metrics needed for the panel + the per-frame
        # flag union (intensity ∪ dip ∪ mother-edge jump) so flagged frames
        # can be overlaid in yellow on the kymograph and mask.
        bg = float(np.percentile(traj, 30))
        peak = float(np.percentile(traj, 98))
        bright_thresh = bg + 0.4 * (peak - bg)
        unmasked_frac = np.zeros(T)
        n_cells_pf = np.zeros(T, dtype=int)
        H_t = m_t.shape[1]
        mother_edge_pf = np.full(T, -1, dtype=int)
        for t in range(T):
            prof = traj[t].mean(axis=1)
            mask_y = (m_t[t] > 0).any(axis=1)
            bright_y = prof > bright_thresh
            unmasked_bright = bright_y & (~mask_y)
            tot = float(prof[bright_y].sum()) if bright_y.any() else 0.0
            um = float(prof[unmasked_bright].sum()) if unmasked_bright.any() else 0.0
            unmasked_frac[t] = um / max(tot, 1e-6)
            lbls = np.unique(m_t[t])
            n_cells_pf[t] = len(lbls) - (1 if 0 in lbls else 0)
            if mask_y.any():
                if me_label == "low":
                    mother_edge_pf[t] = int(np.argmax(mask_y))
                else:
                    mother_edge_pf[t] = int(H_t - 1 - np.argmax(mask_y[::-1]))
        # dip-with-recovery per-frame flag (same logic as in per_fov_metrics_v2)
        max_gap = 5
        dip_flag = np.zeros(T, dtype=bool)
        for tt in range(1, T):
            prev_max = int(n_cells_pf[max(0, tt - max_gap):tt].max())
            if n_cells_pf[tt] >= prev_max:
                continue
            future = n_cells_pf[tt + 1:tt + 1 + max_gap]
            if len(future) and int(future.max()) >= prev_max:
                dip_flag[tt] = True
        # mother-edge jump per-frame flag (>=15 px Δ from previous valid frame)
        edge_jump_flag = np.zeros(T, dtype=bool)
        valid = np.where(mother_edge_pf >= 0)[0]
        for k in range(1, len(valid)):
            tt = int(valid[k]); tprev = int(valid[k - 1])
            if abs(int(mother_edge_pf[tt]) - int(mother_edge_pf[tprev])) >= 15:
                edge_jump_flag[tt] = True
        any_flag = (unmasked_frac > 0.15) | dip_flag | edge_jump_flag
        flagged_frames = list(np.where(any_flag)[0].astype(int))
        # Trench-level header placed ABOVE the kymograph as a figtext block.
        # Two lines: identity + metric values, prevents overlap with axes titles.
        n_dip = int(r.get("n_dip_frames", 0))
        max_dip = int(r.get("max_dip_depth", 0))
        crop_frac = float(r.get("frac_edge_touched", 0.0))
        foc = float(r.get("focus_score", float("nan")))
        verd = r.get("verdict", "")
        line1 = (f"fov={fov}  trench={fti}  closed_end={me_label}  T={T}   "
                 f"focus_score={foc:.4f}   verdict={verd}")
        line2 = (f"n_frames_high_unmasked={int(r['n_frames_high_unmasked'])}   "
                 f"max_unmasked={r['max_unmasked_frac']:.2f}   "
                 f"mother_edge_max_jump={r['mother_edge_max_jump']:.0f}px   "
                 f"n_mother_edge_jumps={int(r['n_mother_edge_jumps'])}   "
                 f"n_dip_frames={n_dip}   "
                 f"max_dip_depth={max_dip}   "
                 f"frac_edge_touched={crop_frac:.2f}")
        # Anchor the trench header at the top of the trench's sub-gridspec.
        bbox = sub[0, :].get_position(fig)
        fig.text(bbox.x0, bbox.y1 + 0.005, line1, ha="left", va="bottom",
                 fontsize=11, fontweight="bold")
        fig.text(bbox.x0, bbox.y1 - 0.001, line2, ha="left", va="top",
                 fontsize=8.5, color="#444")
        render_trench_panel(ax_kymo, ax_mask, ax_curve, ax_profiles,
                            traj, m_t, me_label, unmasked_frac, "",
                            bright_thresh, flagged_frames=flagged_frames)
    fig.suptitle(title, fontsize=13, y=0.999)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Verdict (rule B): drop set = out-of-focus ∪ cropped.
#   - drop_outoffocus : focus_score < focus_cutoff (unsegmentable blur)
#   - drop_cropped    : cells reach either end of the crop window (outermost
#                       3 rows) in at least half the frames: the trench is not
#                       wholly inside its window (at the closed end, the mother
#                       is cut)
#   - drop_unoriented : the trench's lane has no decided closed end
#   Intensity-vs-mask mismatch is now a KEPT-but-flagged signal (flag_intensity)
#   rather than a drop: in-focus bright cells that cellpose under-covered are
#   real data and are retained.  Assigned vectorized so --focus-cutoff is the
#   single knob controlling the out-of-focus drop rate.
# --------------------------------------------------------------------------

VERDICT_ORDER = ["clean", "flag_intensity", "flag_dip", "flag_mother_edge",
                 "drop_cropped", "drop_unoriented", "drop_outoffocus"]
VERDICT_COLORS = {"clean": "C2", "flag_intensity": "orange", "flag_dip": "C4",
                  "flag_mother_edge": "C1", "drop_cropped": "C5",
                  "drop_unoriented": "C7", "drop_outoffocus": "C3"}


def assign_verdict(df: pd.DataFrame, focus_cutoff: float) -> pd.Series:
    """Categorical per-trench verdict.  Assigned low→high priority so a higher
    tier overwrites a lower one; out-of-focus is the top (primary drop)."""
    hi = df["n_frames_high_unmasked"].values
    ndip = df["n_dip_frames"].values
    nej = df["n_mother_edge_jumps"].values
    mej = df["mother_edge_max_jump"].values
    crop = df["frac_edge_touched"].values
    foc = df["focus_score"].values
    v = np.full(len(df), "clean", dtype=object)
    v[hi >= 1] = "flag_intensity"
    v[ndip >= 1] = "flag_dip"
    v[(nej >= 1) | (mej >= 30)] = "flag_mother_edge"
    v[crop >= 0.5] = "drop_cropped"
    v[df["closed_end"].values == ""] = "drop_unoriented"
    v[foc < focus_cutoff] = "drop_outoffocus"
    return pd.Series(v, index=df.index)


# --------------------------------------------------------------------------
# Scorecard
# --------------------------------------------------------------------------

def render_scorecard(df: pd.DataFrame, out_path: str, focus_cutoff: float):
    fig, axes = plt.subplots(3, 3, figsize=(16, 12))
    # Row 1: intensity & mother-edge metrics
    axes[0, 0].hist(df["n_frames_high_unmasked"], bins=range(0, int(df["n_frames_high_unmasked"].max())+2), color="C3")
    axes[0, 0].axvline(10, color="black", ls="--", label="drop thr (10)")
    axes[0, 0].set_title("intensity-vs-mask: n_frames_high_unmasked")
    axes[0, 0].set_xlabel("# flagged frames per trench"); axes[0, 0].set_yscale("log"); axes[0, 0].legend()
    axes[0, 1].hist(df["max_unmasked_frac"], bins=40, color="C3")
    axes[0, 1].set_title("max_unmasked_frac per trench")
    axes[0, 1].set_xlabel("max over T of unmasked-bright fraction"); axes[0, 1].set_yscale("log")
    axes[0, 2].hist(df["mother_edge_max_jump"], bins=40, color="C1")
    axes[0, 2].axvline(30, color="red", ls="--", label="verdict thr (30 px)")
    axes[0, 2].set_title("mother_edge_max_jump")
    axes[0, 2].set_xlabel("largest |Δedge_y| per trench (px)"); axes[0, 2].set_yscale("log"); axes[0, 2].legend()
    # Row 2: NEW v3 metrics
    axes[1, 0].hist(df["n_dip_frames"], bins=range(0, int(df["n_dip_frames"].max())+2), color="C4")
    axes[1, 0].set_title("NEW: n_dip_frames (3-2-3 pattern, etc.)")
    axes[1, 0].set_xlabel("# dip-with-recovery frames per trench"); axes[1, 0].set_yscale("log")
    axes[1, 1].hist(df["max_dip_depth"], bins=range(0, int(df["max_dip_depth"].max())+2), color="C4")
    axes[1, 1].set_title("NEW: max_dip_depth (cells missing in single dip)")
    axes[1, 1].set_xlabel("max depth of any dip event"); axes[1, 1].set_yscale("log")
    axes[1, 2].hist(df["frac_edge_touched"], bins=40, color="C5")
    axes[1, 2].axvline(0.5, color="red", ls="--", label="drop thr (50%)")
    axes[1, 2].set_title("frac_edge_touched: cells at a crop end (cropped trench)")
    axes[1, 2].set_xlabel("frac of frames with cell touching open-end boundary")
    axes[1, 2].set_yscale("log"); axes[1, 2].legend()
    # Row 3: VERDICT + informational
    verdict_counts = df["verdict"].value_counts().reindex(
        VERDICT_ORDER, fill_value=0)
    axes[2, 0].bar(range(len(verdict_counts)), verdict_counts.values,
                   color=[VERDICT_COLORS[v] for v in verdict_counts.index])
    axes[2, 0].set_xticks(range(len(verdict_counts)))
    axes[2, 0].set_xticklabels(verdict_counts.index, rotation=30, ha="right", fontsize=8)
    axes[2, 0].set_title("trench verdicts (rule B)")
    axes[2, 0].set_ylabel("# trenches"); axes[2, 0].set_yscale("log")
    for k, v in enumerate(verdict_counts.values):
        axes[2, 0].text(k, v, f"{v:,}", ha="center", va="bottom", fontsize=7)
    axes[2, 1].hist(df["focus_score"], bins=np.linspace(0, df["focus_score"].quantile(0.99), 60), color="C3")
    axes[2, 1].axvline(focus_cutoff, color="black", ls="--", label=f"drop thr ({focus_cutoff:g})")
    axes[2, 1].set_title("focus_score (sharpness; low=out-of-focus)")
    axes[2, 1].set_xlabel("brightness-normalized Tenengrad"); axes[2, 1].set_yscale("log"); axes[2, 1].legend()
    axes[2, 2].hist(df["med_total_area"], bins=40, color="C0")
    axes[2, 2].set_title("info: median total mask area / frame")
    fig.suptitle(f"Mask QC v3 scorecard  ({len(df):,} trenches)", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Closed end, decided per lane, then the end-dependent metrics it selects
# --------------------------------------------------------------------------

def orient(df: pd.DataFrame, kymo_dir: str, out_dir: str) -> pd.DataFrame:
    """Add closed_end (+ source) per trench, and the metrics of that end: mother_edge_std,
    mother_edge_max_jump, n_mother_edge_jumps (the closed end's row), frac_open_end_touched and
    frac_closed_end_touched (cells in the outermost rows at each end). Writes the lane table."""
    md = pd.read_parquet(os.path.join(kymo_dir, "metadata.parquet"),
                         columns=["file_idx", "file_trench_idx", "row_yc", "mother_side"])
    T, L = O.decide(df, md)
    L.to_parquet(os.path.join(out_dir, "lanes_closed_end.parquet"), index=False)
    df = df.merge(T, on=["file_idx", "file_trench_idx"], how="left")
    hi = (df["closed_end"] == "high").values
    lo = (df["closed_end"] == "low").values
    pick = lambda a, b: np.where(lo, df[a].values, np.where(hi, df[b].values, np.nan))
    df["mother_edge_std"] = pick("edge_std_low", "edge_std_high")
    df["mother_edge_max_jump"] = pick("edge_max_jump_low", "edge_max_jump_high")
    df["n_mother_edge_jumps"] = pick("n_edge_jumps_low", "n_edge_jumps_high")
    df["frac_closed_end_touched"] = pick("touch_low", "touch_high")
    df["frac_open_end_touched"] = pick("touch_high", "touch_low")
    df["frac_edge_touched"] = np.maximum(df["touch_low"].values, df["touch_high"].values)
    print("\n[qc2] closed end per lane (common/orientation.py):", flush=True)
    for line in O.summary(L):
        print(f"[qc2]   {line}", flush=True)
    return df


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--kymograph-dir", required=True)
    ap.add_argument("--channel", default="mCherry")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--top-n", type=int, default=10,
                    help="render top-N worst trenches per metric in gallery")
    ap.add_argument("--mid-n", type=int, default=10,
                    help="render N borderline trenches per metric in gallery")
    ap.add_argument("--focus-cutoff", type=float, default=0.0644,
                    help="focus_score below this => drop_outoffocus (rule B). "
                         "Default 0.0644 = 10th pct of in-focus trenches.")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    flagged_dir = os.path.join(args.out_dir, "flagged")
    os.makedirs(flagged_dir, exist_ok=True)

    mask_files = sorted(glob.glob(os.path.join(args.masks_dir, "masks_*.h5")))
    print(f"[qc2] scanning {len(mask_files):,} FOVs with {args.workers} workers...",
          flush=True)
    t0 = time.time()
    dfs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for m in mask_files:
            file_idx = int(os.path.basename(m).split("_")[1].split(".")[0])
            k = os.path.join(args.kymograph_dir, f"kymograph_{file_idx}.hdf5")
            if not os.path.exists(k):
                print(f"[qc2] missing kymograph for fov={file_idx}", flush=True)
                continue
            futs[ex.submit(per_fov_metrics_v2, (m, k, args.channel))] = file_idx
        for k, fut in enumerate(as_completed(futs), 1):
            fov = futs[fut]
            try:
                dfs.append(fut.result())
            except Exception as exc:
                print(f"[qc2] fov={fov} failed: {type(exc).__name__}: {exc}",
                      flush=True)
            if k % 25 == 0 or k == len(futs):
                print(f"[qc2]   {k:,}/{len(futs):,}  elapsed={time.time()-t0:.0f}s",
                      flush=True)
    df = pd.concat(dfs, ignore_index=True)
    df = orient(df, args.kymograph_dir, args.out_dir)
    df["verdict"] = assign_verdict(df, args.focus_cutoff)
    pq_path = os.path.join(args.out_dir, "qc_per_trench_v2.parquet")
    df.to_parquet(pq_path, index=False)
    print(f"\n[qc2] wrote {pq_path}  ({len(df):,} trenches)  "
          f"focus_cutoff={args.focus_cutoff:g}", flush=True)

    # scorecard
    sc_path = os.path.join(args.out_dir, "scorecard_v2.png")
    render_scorecard(df, sc_path, args.focus_cutoff)
    print(f"[qc2] wrote {sc_path}", flush=True)

    # Galleries — one per primary flag metric
    gallery_specs = [
        ("out_of_focus_worst", df.nsmallest(args.top_n, "focus_score"),
         "NEW: Top-N most out-of-focus (lowest focus_score) — drop-tier under rule B"),
        ("out_of_focus_borderline",
         df[df["focus_score"] >= args.focus_cutoff].nsmallest(args.mid_n, "focus_score"),
         "Borderline: sharpest trenches just ABOVE the focus cutoff (kept)"),
        ("intensity_mismatch_worst", df.nlargest(args.top_n, "n_frames_high_unmasked"),
         "Top-N by intensity-vs-mask: n_frames_high_unmasked (now KEPT-but-flagged unless also out-of-focus)"),
        ("intensity_mismatch_mid",
         df[(df["n_frames_high_unmasked"] >= 1) & (df["n_frames_high_unmasked"] <= 2)]
            .nlargest(args.mid_n, "max_unmasked_frac")
            if (df["n_frames_high_unmasked"] <= 2).any() else df.head(0),
         "Borderline trenches (1-2 flagged frames) — real seg misses in good trenches"),
        ("mother_edge_worst", df.nlargest(args.top_n, "mother_edge_max_jump"),
         "Top-N by mother_edge_max_jump (biggest single edge jump)"),
        ("mother_edge_jumps_worst", df.nlargest(args.top_n, "n_mother_edge_jumps"),
         "Top-N by n_mother_edge_jumps (most ≥15 px edge jumps)"),
        ("cell_count_dip_worst", df.nlargest(args.top_n, "n_dip_frames"),
         "NEW: Top-N by n_dip_frames (3-2-3 / 3-1-3 patterns — missed cells inside frames)"),
        ("cell_count_dip_deep",
         df[df["max_dip_depth"] >= 2].nlargest(args.top_n, "max_dip_depth")
            if (df["max_dip_depth"] >= 2).any() else df.head(0),
         "NEW: Top-N by max_dip_depth ≥ 2 (multi-cell dip-with-recovery)"),
        ("cropped_trench_worst", df.nlargest(args.top_n, "frac_edge_touched"),
         "Top-N by frac_edge_touched (trenches cropped — cells reach an end of the crop window)"),
    ]
    for tag, picks, title in gallery_specs:
        if len(picks) == 0:
            print(f"[qc2] skip {tag}: no trenches met criteria", flush=True)
            continue
        out = os.path.join(flagged_dir, f"{tag}.png")
        render_gallery(picks, args.masks_dir, args.kymograph_dir,
                       args.channel, out, title)
        print(f"[qc2] wrote {out}  (n={len(picks)})", flush=True)

    # Textual summary
    print(f"\n[qc3] SUMMARY across {len(df):,} trenches  (rule B, focus_cutoff={args.focus_cutoff:g}):")
    vc = df["verdict"].value_counts()
    print(f"\n  verdict breakdown:")
    for v in VERDICT_ORDER:
        n = int(vc.get(v, 0))
        print(f"    {v:20s} {n:>8,}  ({n/len(df)*100:5.1f}%)")
    dropped = df["verdict"].str.startswith("drop_")
    print(f"    {'-- DROPPED (rule B) --':20s} {int(dropped.sum()):>8,}  "
          f"({dropped.mean()*100:5.1f}%)   KEPT {len(df)-int(dropped.sum()):,}")
    print(f"\n  raw metric counts:")
    print(f"    focus_score < cutoff:      "
          f"{(df['focus_score']<args.focus_cutoff).sum():>8,}  ({(df['focus_score']<args.focus_cutoff).mean()*100:5.1f}%)")
    print(f"    n_dip_frames > 0:          "
          f"{(df['n_dip_frames']>0).sum():>8,}  ({(df['n_dip_frames']>0).mean()*100:5.1f}%)")
    print(f"    max_dip_depth >= 2:        "
          f"{(df['max_dip_depth']>=2).sum():>8,}  ({(df['max_dip_depth']>=2).mean()*100:5.1f}%)")
    for c in ("frac_edge_touched", "frac_open_end_touched", "frac_closed_end_touched"):
        print(f"    {c + '>=0.5:':27s}"
              f"{(df[c]>=0.5).sum():>8,}  ({(df[c]>=0.5).mean()*100:5.1f}%)")
    print(f"    intensity drop tier (>=10):"
          f"{(df['n_frames_high_unmasked']>=10).sum():>8,}  ({(df['n_frames_high_unmasked']>=10).mean()*100:5.1f}%)")


if __name__ == "__main__":
    main()

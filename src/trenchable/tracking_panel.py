"""One trench tracked again with the run's calibration (the same call the lineage stage made) and
drawn as five rows on one time axis.

  1  the raw crops, frame after frame, closed end at the top (width kept)
  2  the tracked cells on the same coordinates: a bar over the rows each cell spans, lines to what it
     became in the next frame (a fork at a division), tracking errors marked by shape
  3  the length of the cell at the closed end (the mother), with her divisions
  4  the mother's and the whole trench's growth rate per frame pair (the series every summary uses)
  5  every tracked cell's own growth rate per frame pair, coloured by divisions from the mother

Used from the notebook: trenchable.nb.stage3b_trench(key, fov, trench).
"""
from __future__ import annotations

import json
import os

import h5py
import numpy as np

from . import lineage as LN
from . import lineage_cells as LC
from . import lineage_from_masks as LM
from . import orientation as O

SCALE = 2                                                          # display pixels per image pixel
RATE_LIM = (-1.0, 3.5)                                             # per hour, fixed so panels compare


def track(cfg, fov, ti):
    """The crops and the tracking of one trench, read as lineage_from_masks.field reads them."""
    LN.FRAME_MIN = float(cfg["timing"]["frame_interval_min"])
    LC.PER_H = 60.0 / LN.FRAME_MIN
    cal = json.load(open(os.path.join(cfg.lineage_dir, "calibration.json")))
    ce = O.closed_end_of(cfg.qc_parquet, fov)[int(ti)]
    with h5py.File(os.path.join(cfg.masks_dir, f"masks_{fov}.h5"), "r") as mh:
        row = int(np.flatnonzero(mh["trench_idx"][:] == ti)[0])
        T = int(mh.attrs["T"])
        lab = O.closed_low(mh["masks"][row], ce)
    with h5py.File(f"{cfg.kymograph_dir}/kymograph_{fov}.hdf5", "r") as kh:
        K = O.closed_low(kh[cfg["channel"]][int(ti), :T].astype(np.float32), ce)
    c, L, tr, s, geo = LM.track_one(lab, cal["delta"], LM.params_of(cal), cal["delta_mother"])
    return K, c, L, tr, s, ce


def figure(cfg, key, r, label, out_dir):
    import matplotlib.pyplot as plt
    fov, ti = int(r.file_idx), int(r.file_trench_idx)
    K, c, L, tr, s, ce = track(cfg, fov, ti)
    split = cfg["timing"]["split_frame"]
    cells, steps, events = LC.tracks(c, L, tr)
    T, Y, W = K.shape
    strip = K.transpose(1, 0, 2).reshape(Y, T * W)
    lo, hi = np.percentile(strip, [1, 99.7])

    left, right, top, gap = 120, 440, 130, 34
    rows = [("kymo", Y * SCALE), ("track", Y * SCALE), ("length", 190), ("rate", 230), ("cells", 230)]
    width = left + T * W * SCALE + right
    height = top + sum(h for _, h in rows) + gap * (len(rows) - 1) + 80
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    axes, y = {}, height - top
    for name, h in rows:
        y -= h
        axes[name] = fig.add_axes([left / width, y / height, T * W * SCALE / width, h / height])
        y -= gap
    xlim = (0, T * W)
    induct = None if split is None else int(split) * W

    a = axes["kymo"]
    a.imshow(strip, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", aspect="auto", extent=(0, T * W, Y, 0))
    a.set_ylabel("rows from the\nclosed end", color=LC.INK2)
    if induct is not None:
        a.text(induct, -6, "split frame", color=LC.INK2, ha="center", va="bottom", fontsize=10)

    a = axes["track"]
    from matplotlib.colors import LinearSegmentedColormap
    fade = LinearSegmentedColormap.from_list("fade", ["#ffffff", "#d6d5d0"])      # the crops, faded, under the
    a.imshow(strip, cmap=fade, vmin=lo, vmax=hi, interpolation="nearest",          # cells: a cell the masks
             aspect="auto", extent=(0, T * W, Y, 0), zorder=0)                     # miss shows unmarked
    LC.draw_tracking(a, cells, steps, events, W)
    a.set_ylim(Y, 0)
    a.set_ylabel("tracked cells", color=LC.INK2)
    h, lab = LC.identity_legend()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color=LC.INK, marker="x", ls="none", ms=7, mew=1.6),
          Line2D([], [], color=LC.INK, marker="+", ls="none", ms=8, mew=1.6),
          Line2D([], [], color=LC.INK, marker="o", mfc="none", ls="none", ms=7, mew=1.4)]
    lab += ["cell lost", "cell appeared", "two cells read as one"]
    a.legend(h, lab, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=10)

    a = axes["length"]
    a.plot(np.arange(T) * W + W / 2, s["mother_L"], color=LC.MOTHER, lw=2, marker="o", ms=3)
    dv = np.flatnonzero(s["mother_div"] == 1)
    yl = np.nanmax(s["mother_L"]) * 1.12 if np.isfinite(s["mother_L"]).any() else 1
    a.plot((dv + 1) * W, np.full(len(dv), yl * 0.04), ls="none", marker="^", ms=6, color=LC.MOTHER)
    a.set_ylim(0, yl)
    a.set_ylabel("mother length\n(px; ^ division)", color=LC.INK2)

    a = axes["rate"]
    xp = (np.arange(T - 1) + 1) * W
    LC.plot_clipped(a, xp, LC.PER_H * s["bio_lam"], RATE_LIM, color=LC.BIOMASS, lw=1.8, marker="o", ms=3)
    LC.plot_clipped(a, xp, LC.PER_H * s["mother_lam"], RATE_LIM, color=LC.MOTHER, lw=1.8, marker="o", ms=3)
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], color=LC.BIOMASS, lw=1.8, marker="o", ms=3), Line2D([], [], color=LC.MOTHER, lw=1.8, marker="o", ms=3)],
             ["biomass", "mother"], loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=10)
    ends = []
    for arr, name in ((s["bio_lam"], "biomass"), (s["mother_lam"], "mother")):
        ok = np.flatnonzero(np.isfinite(arr))
        if len(ok):
            ends.append([float(np.clip(LC.PER_H * arr[ok[-1]], *RATE_LIM)), xp[ok[-1]] + W, name])
    if len(ends) == 2 and abs(ends[0][0] - ends[1][0]) < 0.4:          # direct labels that would collide
        mid, up = (ends[0][0] + ends[1][0]) / 2, ends[0][0] >= ends[1][0]
        ends[0][0], ends[1][0] = (mid + 0.2, mid - 0.2) if up else (mid - 0.2, mid + 0.2)
    for yv, xv, name in ends:
        a.text(xv, yv, name, color=LC.INK2, va="center", fontsize=10)
    a.set_ylabel("growth rate\n(per hour)", color=LC.INK2)

    a = axes["cells"]
    LC.draw_cell_growth(a, steps, W, mother_lam=s["mother_lam"], ylim=RATE_LIM)
    a.set_ylabel("each tracked cell\n(per hour)", color=LC.INK2)
    a.text(1.01, 1.0, "one line per tracked cell,\ncoloured as the tracked cells\nabove; the mother heavier;\n\u25b3 \u25bd beyond the scale", transform=a.transAxes,
           va="top", ha="left", fontsize=10, color=LC.INK2)

    for name in ("rate", "cells"):
        axes[name].set_ylim(*RATE_LIM)
        axes[name].axhline(0, color="#d9d8d4", lw=0.8, zorder=0)
    ticks = np.arange(0, T, 6)
    for name, a in axes.items():
        a.set_xlim(*xlim)
        if induct is not None:
            a.axvline(induct, color=LC.INK2, lw=1, ls=":", zorder=5)
        a.tick_params(colors=LC.INK2, labelsize=10)
        for sp in a.spines.values():
            sp.set_color("#c9c8c3")
        a.set_xticks(ticks * W + W / 2)
        a.set_xticklabels([f"{t * LN.FRAME_MIN:.0f}" for t in ticks] if name == "cells" else [])
        if name not in ("kymo", "track"):
            a.grid(axis="y", color="#ecebe8", lw=0.8)
            a.set_axisbelow(True)
    axes["cells"].set_xlabel("minutes from the first frame (one column of the strip per frame)", color=LC.INK2)

    g = lambda c: float(r[c]) if c in r.index and r[c] == r[c] else float("nan")
    fig.text(left / width, 1 - 40 / height, f"{key}  field {fov}  trench {ti}  (closed end {ce} in the crop, shown at the top)",
             fontsize=15, color=LC.INK, va="bottom")
    if label:
        fig.text(left / width, 1 - 66 / height, f"label {label}", fontsize=11.5, color=LC.INK2, va="bottom")
    if split is None:
        summ = f"whole movie: mother {g('pre_lin_mlam'):.2f} per h, whole trench {g('pre_lin_blam'):.2f} per h"
    else:
        summ = (f"before / after the split frame: mother {g('pre_lin_mlam'):.2f} / {g('post_lin_mlam'):.2f} per h, whole trench "
                f"{g('pre_lin_blam'):.2f} / {g('post_lin_blam'):.2f} per h")
    summ += (f";  tracking errors per frame pair: lost {g('lin_lost_rate'):.2f}, appeared {g('lin_appear_rate'):.2f}, "
             f"merged {g('lin_merge_rate'):.2f}")
    fig.text(left / width, 1 - 90 / height, summ, fontsize=10, color=LC.INK2, va="bottom")
    name = f"{key}_f{fov}_t{ti}.png"
    fig.savefig(os.path.join(out_dir, name), dpi=100, facecolor="white")
    plt.close(fig)
    return name

"""Cells followed one by one through stage 3b's alignment, for figures: which cell of the next frame each
cell became, how many divisions separate it from the mother, and its own growth rate over each frame pair.

Stage 3b keeps per trench series (the mother, the biomass); this module rebuilds the individual cells
from the same alignment (lineage.track), so a figure shows exactly what the summaries were computed from.

IDENTITY. A cell keeps its track through a continue. At a division of the mother, the daughter at the
closed end keeps the mother's track (the old pole cell stays in the trench, as in every mother machine)
and her sister starts a new track one generation down. At any other division both daughters start new
tracks one generation below their parent. A merge (two cells read as one) starts a new track; a cell
with no ancestor (appeared, or present in the first frame and not at the closed end) has unknown ancestry
and so do its descendants.

GROWTH of a cell over a frame pair: log of its length at t+1 over its length at t, or of its two
daughters' summed length when it divided, per hour. A cell the open end clips (its length is a lower
bound) gets none.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import lineage as LN

PER_H = 60.0 / LN.FRAME_MIN


def tracks(c, L, tr):
    """(cells, steps, events) for one tracked trench (lineage_from_masks.track_one's c, L and tr).

    cells : one row per cell and frame: t, k (rank from the closed end), track, gen (0 the mother, 1 her
            daughters, ...; -1 unknown ancestry), mother (k == 0 at the closed end), y0, y1, cy, L, clip
    steps : one row per cell and frame pair: t, k, track, gen, mother, move (CONT, DIV, ...), j (first
            target at t+1), lam (per hour, NaN when clipped or not continued or divided)
    events: one row per tracking error: t, k, kind ('lost' at t, 'appear' at t, 'merge' at t for the pair
            k, k+1 that became one cell at t+1)"""
    n = c["n"]
    T = len(n)
    mp = (n > 0) & (tr["x"][:, 0] <= LN.WALL_TOL)
    clip = tr["clip"]
    tid = np.full(c["y0"].shape, -1, dtype=int)
    gen = []

    def new(g):
        gen.append(g)
        return len(gen) - 1

    for k in range(int(n[0])):
        tid[0, k] = new(0 if (k == 0 and mp[0]) else -1)
    steps, events = [], []
    for t in range(T - 1):
        nb = int(n[t + 1])
        a_mv = tr["a_mv"][t]
        if a_mv is None:
            for j in range(nb):
                tid[t + 1, j] = new(0 if (j == 0 and mp[t + 1]) else -1)
            continue
        a_tg, b_mv = tr["a_tg"][t], tr["b_mv"][t]
        for i, mv in enumerate(a_mv):
            me = int(tid[t, i])
            g = gen[me]
            j = int(a_tg[i])
            lam = np.nan
            if mv == LN.CONT:
                tid[t + 1, j] = me
                if not (clip[t, i] or clip[t + 1, j]):
                    lam = PER_H * np.log(L[t + 1, j] / L[t, i])
            elif mv == LN.DIV:
                if i == 0 and mp[t] and j == 0:
                    tid[t + 1, j] = me
                    tid[t + 1, j + 1] = new(1)
                else:
                    gd = g + 1 if g >= 0 else -1
                    tid[t + 1, j] = new(gd)
                    tid[t + 1, j + 1] = new(gd)
                if not (clip[t, i] or clip[t + 1, j] or clip[t + 1, j + 1]):
                    lam = PER_H * np.log((L[t + 1, j] + L[t + 1, j + 1]) / L[t, i])
            elif mv == LN.MERGE:
                if i + 1 < len(a_mv) and a_mv[i + 1] == LN.MERGE and a_tg[i + 1] == j:
                    tid[t + 1, j] = new(g)
                    events.append(dict(t=t, k=i, kind="merge"))
            elif mv == LN.LOST:
                events.append(dict(t=t, k=i, kind="lost"))
            steps.append(dict(t=t, k=i, track=me, gen=g, mother=bool(i == 0 and mp[t]), move=int(mv),
                              j=j, lam=lam))
        for j in range(nb):
            if b_mv[j] == LN.APPEAR:
                tid[t + 1, j] = new(0 if (j == 0 and mp[t + 1]) else -1)
                events.append(dict(t=t + 1, k=j, kind="appear"))
            elif tid[t + 1, j] < 0:
                tid[t + 1, j] = new(-1)
    rows = []
    for t in range(T):
        for k in range(int(n[t])):
            me = int(tid[t, k])
            rows.append(dict(t=t, k=k, track=me, gen=gen[me], mother=bool(k == 0 and mp[t]),
                             y0=float(c["y0"][t, k]), y1=float(c["y1"][t, k]), cy=float(c["cy"][t, k]),
                             L=float(L[t, k]), clip=bool(clip[t, k])))
    return (pd.DataFrame(rows), pd.DataFrame(steps, columns=["t", "k", "track", "gen", "mother", "move", "j", "lam"]),
            pd.DataFrame(events, columns=["t", "k", "kind"]))


# ------------------------------------------------------------------------------------------- drawing
MOTHER = "#eb6834"                                   # reference palette, categorical slot 2
BIOMASS = "#2a78d6"                                  # categorical slot 1
GEN = {1: "#104281", 2: "#256abf", 3: "#5598e7", 4: "#86b6ef"}   # ordinal blue, generation 4 and beyond
UNKNOWN = "#8d8c87"
INK, INK2 = "#0b0b0b", "#52514e"
BAR_GAP = 0.6                                        # rows left empty at each end of a cell's bar, so
                                                     # neighbouring cells read as two


def colour(gen, mother):
    if mother:
        return MOTHER
    if gen < 0:
        return UNKNOWN
    return GEN[min(max(gen, 1), 4)]


def identity_legend():
    """(handles, labels) for the identity colours, shared by draw_tracking and draw_cell_growth."""
    from matplotlib.lines import Line2D
    items = [(MOTHER, "mother (cell at the closed end)"), (GEN[1], "her daughters"), (GEN[2], "granddaughters"),
             (GEN[3], "3 divisions from the mother"), (GEN[4], "4 or more"),
             (UNKNOWN, "ancestry unknown (first frame or appeared)")]
    return [Line2D([], [], color=col, lw=4) for col, _ in items], [lab for _, lab in items]


def draw_tracking(ax, cells, steps, events, W):
    """The tracked cells on the kymograph's coordinates: frame t occupies x in [t W, (t+1) W), row r occupies
    y in [r, r+1) from the closed end. Each cell is a bar over the rows it spans; lines join it to what it became in
    the next frame (two lines at a division); errors are marked by shape (x lost, + appeared, open
    circle merged)."""
    bw = 0.62 * W
    pos = {(int(r.t), int(r.k)): r for r in cells.itertuples()}
    for r in cells.itertuples():
        x = r.t * W + W / 2
        ax.plot([x, x], [r.y0 + BAR_GAP, r.y1 + 1 - BAR_GAP], color=colour(r.gen, r.mother),
                lw=2.2 if not r.mother else 3.0, solid_capstyle="butt", alpha=0.45 if r.clip else 1.0, zorder=3)
    for s in steps.itertuples():
        if s.move not in (LN.CONT, LN.DIV, LN.MERGE):
            continue
        a = pos.get((int(s.t), int(s.k)))
        targets = [int(s.j)] + ([int(s.j) + 1] if s.move == LN.DIV else [])
        for j in targets:
            b = pos.get((int(s.t) + 1, j))
            if a is None or b is None:
                continue
            ax.plot([a.t * W + W / 2 + bw / 2, b.t * W + W / 2 - bw / 2], [a.cy + 0.5, b.cy + 0.5],
                    color=colour(s.gen, s.mother), lw=0.9, ls="--" if s.move == LN.MERGE else "-", zorder=2)
    for e in events.itertuples():
        r = pos.get((int(e.t), int(e.k)))
        if r is None:
            continue
        x = r.t * W + W / 2
        if e.kind == "lost":
            ax.plot(x + W / 2, r.cy + 0.5, marker="x", ms=7, mew=1.6, color=INK, zorder=4)
        elif e.kind == "appear":
            ax.plot(x - W / 2, r.cy + 0.5, marker="+", ms=8, mew=1.6, color=INK, zorder=4)
        else:
            ax.plot(x + W / 2, r.cy + 0.5, marker="o", ms=7, mfc="none", mew=1.4, color=INK, zorder=4)


def plot_clipped(ax, x, y, ylim, **kw):
    """A line of y over x; with ylim, values beyond it are drawn at the limit as open triangles pointing
    out of the plot, so a fixed scale never hides a value."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if ylim is None:
        ax.plot(x, y, **kw)
        return
    lo, hi = ylim
    yc = np.clip(y, lo, hi)
    ax.plot(x, yc, **kw)
    for m, sel in (("^", y > hi), ("v", y < lo)):
        if sel.any():
            ax.plot(x[sel], yc[sel], ls="none", marker=m, ms=7, mfc="white", mec=kw.get("color", INK), mew=1.4,
                    zorder=kw.get("zorder", 2) + 1, clip_on=False)


def draw_cell_growth(ax, steps, W, mother_lam=None, ylim=None):
    """Each tracked cell's growth rate (per hour) over each frame pair, at the boundary between the two
    frames: one line per cell, coloured by its generation from the mother; the mother as a heavier line.
    With ylim, values beyond it are marked at the limit (plot_clipped)."""
    st = steps[np.isfinite(steps.lam) & ~steps.mother]
    for _, g in st.groupby("track"):
        g = g.sort_values("t")
        x = (g.t.values + 1) * W
        brk = np.flatnonzero(np.diff(g.t.values) > 1) + 1         # a gap in a track breaks its line
        for xs, ys in zip(np.split(x, brk), np.split(g.lam.values, brk)):
            col = colour(int(g.gen.iloc[0]), False)
            plot_clipped(ax, xs, ys, ylim, color=col, lw=1.1, marker="o", ms=3.2, mfc=col, mec="none", alpha=0.9, zorder=2)
    if mother_lam is not None:
        x = (np.arange(len(mother_lam)) + 1) * W
        plot_clipped(ax, x, PER_H * np.asarray(mother_lam), ylim, color=MOTHER, lw=2.2, marker="o", ms=3.6, zorder=3)

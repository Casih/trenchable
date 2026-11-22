"""Stage 3b: lineage tracking in the mother machine, and growth measured on cells rather than slots.

WHY. Stage 3 ranks cells by distance from the closed end in every frame independently, so a slot is a
rank and not a cell: whenever a cell divides or leaves, every slot beyond it changes occupant. A growth
rate computed from a slot's length series mixes cells. This stage follows cells from frame to frame.

THE GEOMETRY THAT MAKES TRACKING TRACTABLE. A trench is closed at one end and cells keep their order:
nothing passes anything. So matching one frame to the next is a one dimensional, order preserving
alignment from the closed end. Each cell at t either continues as one cell at t+1, divides into two
consecutive cells, or (only beyond the last matched cell) leaves through the open end. Because every
cell grows, positions measured from the closed end stretch by the frame's growth factor g, and a
cell's length is multiplied by g. A dynamic program finds the alignment with the least cost, for
the g that fits best, frame pair by frame pair.

GROWTH PRIOR. A trench's growth changes smoothly from one frame pair to the next, but a pair aligned on
its own can pick a growth factor far from its neighbours' when that explains a segmentation error more
cheaply than the error itself. In a trench of a few long cells, a cell the mask splits in two at t and
reads whole at t+1 costs a merge (k_merge) as it is; read instead as the closed end cell dividing into
herself and the cell below, at the top of the g grid, the two pieces are carried past the open end and
leave at no cost. That pair then reads growth faster than a 14 min doubling. So every pair is aligned
twice: first on its own, then with a cost on its log growth factor, Gaussian, centred on the median of the
first pass's log growth factors over the PRIOR_HALF pairs on either side (itself excluded; no cost with
fewer than two of them), of width the chip's own spread of that difference before induction
(`calibrate_growth`). Growth rates are still the measured lengths under the chosen moves: the prior only
decides between moves.

ORIENTATION. Every label movie is read with the trench's closed end at LOW y: stage 2b decides the
closed end lane by lane (common/orientation.py) and the driver flips a movie whose closed end is at high
y before anything here sees it. `geometry` still measures how far the cell at each end moves from frame
to frame and reports the trench as `orient_ok` when the low y end is the steadier one.

LENGTH. Two measures are made of every cell: the extent along the trench (`len_ext`, rows spanned) and the
spherocylinder length implied by the mask's area and its median row width (`len_sc`). Growth rates are
log ratios, so a constant scale error cancels but a constant offset does not. Two offsets (px, added to
measured lengths) are calibrated per chip (see `calibrate_delta`): `delta_mother` for the cell at the
closed end, whose mask reaches further than the others (her daughter there reads 12 to 17% longer than
her sister on every chip without it), and `delta` for every other cell. They make the mother's two
daughters equal on average, and her growth over a frame pair the same whether or not she divided in
between.

GROWTH, per frame pair:
  mother  : the cell at the closed end. Its growth is length(t+1)/length(t), or the sum of its two
            daughters' lengths over its own when it divided, so every frame pair is a measurement and a
            division never has to be skipped.
  biomass : summed length of every matched cell's descendants over the summed length of the cells, for
            all cells that stay in the trench and are not clipped by the open end.
  others  : the same biomass with the mother excluded.
Volume versions use the spherocylinder volume from length and width.
"""
import numpy as np
import numba

MIN_AREA = 15            # px; the stage 3 cut for a labelled object to count as a cell
WALL_TOL = 8.0           # px; the mother's outer pole is within this of the closed end
CLIP_TOL = 3.0           # px; a cell reaching within this of the open end may be partly outside
FRAME_MIN = 10.0         # minutes between frames
G_GRID = np.exp(np.arange(-0.15, 0.5001, 0.025))      # growth factors tried per frame pair; the top, a
                                                      # doubling in 14 min, is faster than E. coli grows

# move codes for a cell of frame t
CONT, DIV, LOST, MERGE, EXIT = 1, 2, 3, 5, 7
APPEAR = 4               # a cell of frame t+1 with no ancestor
PRIOR_HALF = 3           # pairs on either side whose growth factors centre the growth prior


class Params:
    """Cost model of the alignment. Each term is a squared z over 2; penalties are in the same units.
    sL: log length noise; sP0 + sP1 * x: position noise at distance x from the closed end; sR: spread of
    the log length ratio of two sisters (the one nearer the closed end over the other), centred on 0, or
    on mu0 for a division of the cell at the closed end, whose daughter there reads longer than her sister
    on every chip (see `calibrate_sisters`); k_*: costs of a cell lost, appearing, merging, or leaving while
    far from the exit; sG: width of the growth prior on a pair's log growth factor (0: none). A cell
    clipped by the open end is longer than it reads, so its length is a lower bound: the length term then
    counts only a discrepancy in the direction the bound can show (`_censor`).
    The defaults are the wide priors the calibration tracks with; the driver tracks with the chip's own."""
    def __init__(self, sL=0.10, sP0=3.0, sP1=0.08, sR=0.25, k_lost=6.0, k_appear=6.0, k_merge=8.0,
                 k_exitfar=6.0, k_div=0.0, mu0=0.0, sG=0.10):
        self.v = np.array([sL, sP0, sP1, sR, k_lost, k_appear, k_merge, k_exitfar, k_div, mu0, sG], float)


# --------------------------------------------------------------------------------------------- cells
def cells(lab, min_area=MIN_AREA):
    """Per frame cell geometry from a (T, Y, X) label movie, closed end at y = 0.

    Returns a dict of (T, K) arrays, NaN padded, cells ordered from the closed end: y0 and y1 (first and
    last row), area, width (median pixels per row over the middle 60% of the cell's rows), cy (centroid),
    and n (T,) cells per frame."""
    T, Y, X = lab.shape
    K = int(lab.max())
    out = {k: np.full((T, 1), np.nan) for k in ("y0", "y1", "area", "width", "cy")}
    out["n"] = np.zeros(T, int)
    if K == 0:
        return out
    m = lab > 0
    tt, rr, _ = np.nonzero(m)
    key = (tt * (K + 1) + lab[m].astype(np.int64)) * Y + rr
    cnt = np.bincount(key, minlength=T * (K + 1) * Y).reshape(T, K + 1, Y)[:, 1:, :].astype(float)
    area = cnt.sum(axis=2)
    ok = area >= min_area
    on = cnt > 0
    y0 = np.where(ok, on.argmax(axis=2), np.nan)
    y1 = np.where(ok, Y - 1 - on[:, :, ::-1].argmax(axis=2), np.nan)
    rows = np.arange(Y)[None, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        cy = (cnt * rows).sum(axis=2) / np.where(area > 0, area, np.nan)
        span = y1 - y0
        lo = (y0 + 0.2 * span)[..., None]; hi = (y1 - 0.2 * span)[..., None]
        mid = np.where((rows >= np.floor(lo)) & (rows <= np.ceil(hi)) & on, cnt, np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        width = np.nanmedian(mid, axis=2)
    width = np.where(ok, width, np.nan)
    nmax = int(ok.sum(axis=1).max())
    if nmax == 0:
        return out
    order = np.argsort(np.where(ok, cy, np.inf), axis=1)[:, :nmax]
    take = lambda a: np.take_along_axis(np.where(ok, a, np.nan), order, axis=1)
    out = dict(y0=take(y0), y1=take(y1), area=take(area), width=take(width), cy=take(cy))
    out["n"] = ok.sum(axis=1)
    return out


def lengths(c):
    """The two length measures (px). len_sc inverts area = w (L - w) + pi w^2 / 4 for L."""
    ext = c["y1"] - c["y0"] + 1.0
    w = c["width"]
    with np.errstate(invalid="ignore", divide="ignore"):
        sc = c["area"] / w + w * (1.0 - np.pi / 4.0)
    return ext, sc


def volume(L, w):
    """Spherocylinder volume (px^3) of total length L and width w; a sphere of diameter L when L <= w."""
    with np.errstate(invalid="ignore"):
        return np.where(L > w, np.pi * w ** 2 * (L - w) / 4.0 + np.pi * w ** 3 / 6.0, np.pi * L ** 3 / 6.0)


def geometry(c):
    """Wall and exit positions (crop rows) and the orientation check for one trench.

    wall  : median outer pole of the closed end cell; exit : 95th percentile of the open end edge.
    stab_low / stab_high : median frame to frame movement of the cell at each end. The closed end cell
    barely moves; the open end cell is replaced every frame or two."""
    n = c["n"]
    has = n > 0
    if has.sum() < 3:
        return dict(wall=np.nan, exit=np.nan, stab_low=np.nan, stab_high=np.nan, orient_ok=False)
    first = c["y0"][:, 0]
    last = np.array([c["y1"][t, n[t] - 1] if n[t] else np.nan for t in range(len(n))])
    wall = float(np.nanmedian(first[has]))
    exit_ = float(np.nanpercentile(last[has], 95))
    d_low = np.abs(np.diff(first)); d_high = np.abs(np.diff(last))
    sl = float(np.nanmedian(d_low)) if np.isfinite(d_low).any() else np.nan
    sh = float(np.nanmedian(d_high)) if np.isfinite(d_high).any() else np.nan
    return dict(wall=wall, exit=exit_, stab_low=sl, stab_high=sh,
                orient_ok=bool(np.isfinite(sl) and np.isfinite(sh) and sl <= sh))


# ------------------------------------------------------------------------------------------- tracker
@numba.njit(cache=True)
def _censor(z, b_low, a_low):
    """z = (log observed - log predicted) / s, where an observed length clipped by the open end is a lower
    bound (b_low) and so is a prediction made from a clipped cell (a_low). A lower bound on the observed
    length can only show it too long, a lower bound on the prediction only shows it too short."""
    if b_low and a_low:
        return 0.0
    if b_low:
        return max(z, 0.0)
    if a_low:
        return min(z, 0.0)
    return z


@numba.njit(cache=True)
def _align(a_x, a_L, a_clip, na, b_x, b_L, b_clip, nb, g, x_exit, p):
    """One frame pair, one growth factor: the least cost order preserving alignment.

    a_*: frame t cells (x = start position from the wall, L = corrected length), b_*: frame t+1.
    Returns (cost, moves of a (code), target of a (first b index or -1), source of b (a index or -1),
    move of b)."""
    sL, sP0, sP1, sR, k_lost, k_appear, k_merge, k_exitfar, k_div, mu0 = (
        p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9])
    INF = 1e18
    D = np.full((na + 1, nb + 1), INF)
    B = np.full((na + 1, nb + 1), -1, np.int64)
    D[0, 0] = 0.0
    for i in range(na + 1):
        for j in range(nb + 1):
            d = D[i, j]
            if d >= INF:
                continue
            if i < na and j < nb:                                       # continue
                z = _censor((np.log(b_L[j]) - np.log(g * a_L[i])) / sL, b_clip[j], a_clip[i])
                px = g * a_x[i]
                zp = (b_x[j] - px) / (sP0 + sP1 * abs(px))
                c = d + 0.5 * z * z + 0.5 * zp * zp
                if c < D[i + 1, j + 1]:
                    D[i + 1, j + 1] = c; B[i + 1, j + 1] = CONT
            if i < na and j + 1 < nb:                                   # divide into j, j+1
                z = _censor((np.log(b_L[j] + b_L[j + 1]) - np.log(g * a_L[i])) / sL, b_clip[j + 1], a_clip[i])
                px = g * a_x[i]
                zp = (b_x[j] - px) / (sP0 + sP1 * abs(px))
                zr = 0.0 if b_clip[j + 1] else (np.log(b_L[j] / b_L[j + 1]) - (mu0 if i == 0 else 0.0)) / sR
                c = d + 0.5 * z * z + 0.5 * zp * zp + 0.5 * zr * zr + k_div
                if c < D[i + 1, j + 2]:
                    D[i + 1, j + 2] = c; B[i + 1, j + 2] = DIV
            if i < na:                                                  # lost (not found at t+1)
                c = d + k_lost
                if c < D[i + 1, j]:
                    D[i + 1, j] = c; B[i + 1, j] = LOST
            if j < nb:                                                  # appears (no ancestor)
                c = d + k_appear
                if c < D[i, j + 1]:
                    D[i, j + 1] = c; B[i, j + 1] = APPEAR
            if i + 1 < na and j < nb:                                   # two cells read as one
                z = _censor((np.log(b_L[j]) - np.log(g * (a_L[i] + a_L[i + 1]))) / sL, b_clip[j], a_clip[i + 1])
                px = g * a_x[i]
                zp = (b_x[j] - px) / (sP0 + sP1 * abs(px))
                c = d + 0.5 * z * z + 0.5 * zp * zp + k_merge
                if c < D[i + 2, j + 1]:
                    D[i + 2, j + 1] = c; B[i + 2, j + 1] = MERGE
    # cells beyond the last matched one leave through the open end; cheap only if they were near it
    best = INF; bi = -1
    for i in range(na + 1):
        if D[i, nb] >= INF:
            continue
        e = 0.0
        for k in range(i, na):
            if g * (a_x[k] + a_L[k]) < x_exit - 2.0 * a_L[k]:
                e += k_exitfar
        if D[i, nb] + e < best:
            best = D[i, nb] + e; bi = i
    a_mv = np.full(na, EXIT, np.int64); a_tg = np.full(na, -1, np.int64)
    b_src = np.full(nb, -1, np.int64); b_mv = np.full(nb, APPEAR, np.int64)
    i = bi; j = nb
    while i > 0 or j > 0:
        mv = B[i, j]
        if mv == CONT:
            a_mv[i - 1] = CONT; a_tg[i - 1] = j - 1; b_src[j - 1] = i - 1; b_mv[j - 1] = CONT
            i -= 1; j -= 1
        elif mv == DIV:
            a_mv[i - 1] = DIV; a_tg[i - 1] = j - 2
            b_src[j - 2] = i - 1; b_src[j - 1] = i - 1; b_mv[j - 2] = DIV; b_mv[j - 1] = DIV
            i -= 1; j -= 2
        elif mv == LOST:
            a_mv[i - 1] = LOST; i -= 1
        elif mv == APPEAR:
            b_mv[j - 1] = APPEAR; j -= 1
        elif mv == MERGE:
            a_mv[i - 2] = MERGE; a_mv[i - 1] = MERGE; a_tg[i - 2] = j - 1; a_tg[i - 1] = j - 1
            b_src[j - 1] = i - 2; b_mv[j - 1] = MERGE
            i -= 2; j -= 1
        else:
            break
    return best, a_mv, a_tg, b_src, b_mv


@numba.njit(cache=True)
def _biomass_ratio(a_L, a_clip, a_mv, a_tg, b_L, b_clip, b_src, skip0):
    """Summed descendant length over summed ancestor length, matched and unclipped cells only."""
    num = 0.0; den = 0.0
    for i in range(a_L.shape[0]):
        if skip0 and i == 0:
            continue
        mv = a_mv[i]
        if a_clip[i] or not (mv == CONT or mv == DIV or mv == MERGE):
            continue
        if mv == MERGE and (i + 1 >= a_L.shape[0] or a_tg[i + 1] != a_tg[i]):
            continue                         # count a merged pair once, from its first cell
        j = a_tg[i]
        span = 2 if mv == DIV else 1
        clipped = False
        s = 0.0
        for q in range(j, j + span):
            if b_clip[q]:
                clipped = True
            s += b_L[q]
        a = a_L[i] + (a_L[i + 1] if mv == MERGE else 0.0)
        if clipped or (mv == MERGE and a_clip[i + 1]):
            continue
        num += s; den += a
    return num, den


@numba.njit(cache=True)
def _gcost(g, ref, sG):
    """The growth prior's cost of growth factor g: Gaussian in log g around ref (the neighbouring pairs'
    median log growth factor) with width sG; none when ref is NaN or sG is 0."""
    if sG <= 0.0 or not np.isfinite(ref):
        return 0.0
    z = (np.log(g) - ref) / sG
    return 0.5 * z * z


@numba.njit(cache=True)
def _track_pair(a_x, a_L, a_clip, b_x, b_L, b_clip, x_exit, p, grid, ref):
    """Best growth factor on the grid, then refit g from the matched biomass and align once more. Every
    growth factor tried also pays the growth prior around ref (NaN: no prior)."""
    na = a_L.shape[0]; nb = b_L.shape[0]
    sG = p[10]
    best = 1e18; gb = 1.0
    for k in range(grid.shape[0]):
        c, _, _, _, _ = _align(a_x, a_L, a_clip, na, b_x, b_L, b_clip, nb, grid[k], x_exit, p)
        c += _gcost(grid[k], ref, sG)
        if c < best:
            best = c; gb = grid[k]
    c, a_mv, a_tg, b_src, b_mv = _align(a_x, a_L, a_clip, na, b_x, b_L, b_clip, nb, gb, x_exit, p)
    c += _gcost(gb, ref, sG)
    num, den = _biomass_ratio(a_L, a_clip, a_mv, a_tg, b_L, b_clip, b_src, False)
    if den > 0 and num > 0:
        g2 = min(max(num / den, grid[0]), grid[grid.shape[0] - 1])
        c2, a2, t2, s2, m2 = _align(a_x, a_L, a_clip, na, b_x, b_L, b_clip, nb, g2, x_exit, p)
        c2 += _gcost(g2, ref, sG)
        if c2 <= c:
            return c2, g2, a2, t2, s2, m2
    return c, gb, a_mv, a_tg, b_src, b_mv


def _neighbour_ref(lg, h=PRIOR_HALF, need=2):
    """Median of lg over the h pairs on either side of each pair, the pair itself excluded; NaN with fewer
    than `need` finite values."""
    out = np.full(len(lg), np.nan)
    for t in range(len(lg)):
        v = np.concatenate((lg[max(0, t - h):t], lg[t + 1:t + h + 1]))
        v = v[np.isfinite(v)]
        if len(v) >= need:
            out[t] = np.median(v)
    return out


def track(c, L, geo, params=None, grid=G_GRID):
    """Align every consecutive frame pair of one trench: each pair on its own, then again under the growth
    prior (module docstring).

    c: output of cells(); L: (T, K) corrected lengths, at least 1 px (track_one floors them, so a one row
    fragment never reaches a log or a ratio at zero); geo: output of geometry().
    Returns a dict of per pair lists: cost (the alignment's plus the prior's), g, g_free (the growth factor
    of the pair aligned on its own), changed (the prior changed the moves), and the move arrays."""
    p = (params or Params()).v
    T = len(c["n"])
    x = c["y0"] - geo["wall"]
    x_exit = geo["exit"] - geo["wall"]
    far = c["y1"] - geo["wall"]
    clip = far >= x_exit - CLIP_TOL
    res = dict(cost=np.full(T - 1, np.nan), g=np.full(T - 1, np.nan), g_free=np.full(T - 1, np.nan),
               changed=np.zeros(T - 1, bool), a_mv=[None] * (T - 1), a_tg=[None] * (T - 1),
               b_src=[None] * (T - 1), b_mv=[None] * (T - 1))

    def pair(t, ref):
        na, nb = int(c["n"][t]), int(c["n"][t + 1])
        return _track_pair(
            np.ascontiguousarray(x[t, :na]), np.ascontiguousarray(L[t, :na]), np.ascontiguousarray(clip[t, :na]),
            np.ascontiguousarray(x[t + 1, :nb]), np.ascontiguousarray(L[t + 1, :nb]),
            np.ascontiguousarray(clip[t + 1, :nb]), float(x_exit), p, grid, ref)

    pairs = [t for t in range(T - 1) if c["n"][t] > 0 and c["n"][t + 1] > 0]
    free = {t: pair(t, np.nan) for t in pairs}
    for t in pairs:
        res["g_free"][t] = free[t][1]
    ref = _neighbour_ref(np.log(res["g_free"])) if p[10] > 0 else np.full(T - 1, np.nan)
    for t in pairs:
        out = pair(t, ref[t]) if np.isfinite(ref[t]) else free[t]
        res["changed"][t] = not (np.array_equal(out[2], free[t][2]) and np.array_equal(out[3], free[t][3])
                                 and np.array_equal(out[5], free[t][5]))
        res["cost"][t], res["g"][t] = out[0], out[1]
        res["a_mv"][t], res["a_tg"][t], res["b_src"][t], res["b_mv"][t] = out[2], out[3], out[4], out[5]
    res["clip"] = clip; res["x"] = x
    return res


# ------------------------------------------------------------------------------------------- series
def series(c, L, V, geo, tr):
    """Per frame and per frame pair series of one trench (log growth per frame pair, not per hour).

    mother_present (T), mother_L, mother_V (T); mother_lam, mother_lamv, mother_div (T-1);
    bio_lam, bio_lamv, other_lam (T-1); n_cells (T); n_lost, n_appear, n_merge (T-1)."""
    T = len(c["n"])
    n = c["n"]
    x = tr["x"]
    mp = (n > 0) & (x[:, 0] <= WALL_TOL)
    # v3 addition, priority 1.2. A mother clipped at the open end has her RATE destroyed, because a
    # length she overruns cannot give a growth increment, but her LENGTH is still a lower bound and
    # it is exactly the measurement a filamentation detector wants. The flag is recorded so a
    # consumer can tell a measured length from a lower bound one, and mother_L is retained either
    # way rather than dropped.
    _clip0 = tr["clip"][:, 0].astype(bool) if "clip" in tr and tr["clip"].ndim == 2 else np.zeros(T, bool)
    s = dict(mother_present=mp, mother_L=np.where(mp, L[:, 0], np.nan), mother_V=np.where(mp, V[:, 0], np.nan),
             n_cells=n.astype(float), mother_clipped=_clip0[:T].astype(float))
    for k in ("mother_lam", "mother_lamv", "mother_div", "bio_lam", "bio_lamv", "other_lam",
              "n_lost", "n_appear", "n_merge"):
        s[k] = np.full(T - 1, np.nan)
    clip = tr["clip"]
    for t in range(T - 1):
        a_mv = tr["a_mv"][t]
        if a_mv is None:
            continue
        a_tg, b_src, b_mv = tr["a_tg"][t], tr["b_src"][t], tr["b_mv"][t]
        na, nb = len(a_mv), len(b_mv)
        s["n_lost"][t] = float((a_mv == LOST).sum()); s["n_appear"][t] = float((b_mv == APPEAR).sum())
        s["n_merge"][t] = float((b_mv == MERGE).sum())
        if mp[t] and mp[t + 1] and a_tg[0] == 0 and not clip[t, 0] and a_mv[0] in (CONT, DIV):
            if a_mv[0] == CONT:
                s["mother_lam"][t] = np.log(L[t + 1, 0] / L[t, 0]); s["mother_lamv"][t] = np.log(V[t + 1, 0] / V[t, 0])
                s["mother_div"][t] = 0.0
            elif nb > 1 and not clip[t + 1, 1]:
                s["mother_lam"][t] = np.log((L[t + 1, 0] + L[t + 1, 1]) / L[t, 0])
                s["mother_lamv"][t] = np.log((V[t + 1, 0] + V[t + 1, 1]) / V[t, 0])
                s["mother_div"][t] = 1.0
        for nm, arr, skip0 in (("bio_lam", L, False), ("bio_lamv", V, False), ("other_lam", L, True)):
            num, den = _biomass_ratio(np.ascontiguousarray(arr[t, :na]), np.ascontiguousarray(clip[t, :na]), a_mv, a_tg,
                                      np.ascontiguousarray(arr[t + 1, :nb]), np.ascontiguousarray(clip[t + 1, :nb]),
                                      b_src, skip0)
            if den > 0 and num > 0:
                s[nm][t] = np.log(num / den)
    return s


# ------------------------------------------------------------------------------------- calibration
def division_steps(c, L, geo, tr, last_pair):
    """The mother's frame pairs before `last_pair`, as rows (division?, L0, L1a, L1b): L0 her length at t,
    L1a her length at t+1 (her own, or the first daughter's), L1b the second daughter's (0 if none).
    Only pairs where she is present and unclipped at both frames and matched to the first cell."""
    x = tr["x"]
    mp = (c["n"] > 0) & (x[:, 0] <= WALL_TOL)
    rows = []
    for t in range(min(last_pair, len(c["n"]) - 1)):
        mv = tr["a_mv"][t]
        if mv is None or not (mp[t] and mp[t + 1]) or tr["a_tg"][t][0] != 0 or tr["clip"][t, 0]:
            continue
        if mv[0] == CONT:
            rows.append((0.0, L[t, 0], L[t + 1, 0], 0.0))
        elif mv[0] == DIV and c["n"][t + 1] > 1 and not tr["clip"][t + 1, 1]:
            rows.append((1.0, L[t, 0], L[t + 1, 0], L[t + 1, 1]))
    return rows


def calibrate_delta(rows, grid=np.arange(-6.0, 6.0001, 0.25)):
    """The boundary offsets: delta (px, added to every length) and delta_mother (added instead to the cell
    at the closed end). For each delta on the grid, delta_mother is the one that makes the mother's two
    daughters equal on average (median of L1b + delta - L1a); delta is then the one at which the mother's
    median growth over a frame pair is the same with and without a division in between. A mask boundary
    that sits a constant distance outside the cell adds that distance to every length; a division
    doubles its share of the summed daughter lengths, so the wrong delta separates the two medians.
    rows: output of division_steps (pre induction, measured with delta 0). Rows with a length at or below
    the grid's largest negative offset plus one pixel (fragments, never a mother) are left out, so every
    candidate delta is scored on the same rows. Returns a dict."""
    a = np.asarray(rows, float)
    floor = max(0.0, -float(grid.min())) + 1.0
    a = a[(a[:, 1] > floor) & (a[:, 2] > floor) & ((a[:, 0] == 0) | (a[:, 3] > floor))]
    cont, div = a[a[:, 0] == 0], a[a[:, 0] == 1]
    best = None
    for d in grid:
        dm = float(np.median(div[:, 3] + d - div[:, 2]))
        with np.errstate(invalid="ignore", divide="ignore"):
            lc = np.median(np.log((cont[:, 2] + dm) / (cont[:, 1] + dm)))
            ld = np.median(np.log((div[:, 2] + dm + div[:, 3] + d) / (div[:, 1] + dm)))
        if np.isfinite(ld - lc) and (best is None or abs(ld - lc) < abs(best[2])):
            best = (float(d), dm, float(ld - lc), float(lc), float(ld))
    d, dm, gap, lc, ld = best
    return dict(delta=d, delta_mother=dm, gap=gap, lam_continue=lc, lam_division=ld,
                doubling_min=float(FRAME_MIN * np.log(2) / lc) if lc > 0 else np.nan,
                n_continue=int(len(cont)), n_division=int(len(div)))


def growth_steps(tr, last_pair):
    """Each pair's log growth factor aligned on its own (g_free) minus the median of its neighbours',
    for the pairs before `last_pair` that have both (input to calibrate_growth)."""
    lg = np.log(tr["g_free"])
    r = (lg - _neighbour_ref(lg))[:last_pair]
    return r[np.isfinite(r)].tolist()


def calibrate_growth(resid):
    """Width of the growth prior, sG: the spread (1.4826 x MAD) of growth_steps over the calibration
    trenches' pairs before induction."""
    r = np.asarray(resid, float)
    return dict(g_sd=float(1.4826 * np.median(np.abs(r - np.median(r)))), n_growth=int(len(r)))


def calibrate_sisters(rows, delta, delta_mother):
    """Centre and spread (median, 1.4826 x MAD) of log(daughter at the closed end / her sister) over the
    mother's divisions in `rows` (division_steps output, lengths measured with no offset), with the
    offsets added. These set the tracker's sister prior: mu0 for the cell at the closed end (near 0 once
    delta_mother is applied), sR for every division (the spread of the other divisions, centred on 0, is
    the same within 0.01 on the vehicle chips)."""
    a = np.asarray(rows, float)
    d = a[(a[:, 0] == 1) & (a[:, 2] + delta_mother > 1.0) & (a[:, 3] + delta > 1.0)]
    lr = np.log((d[:, 2] + delta_mother) / (d[:, 3] + delta))
    lr = lr[np.isfinite(lr)]
    mu = float(np.median(lr))
    return dict(sister_mu_mother=mu, sister_sd=float(1.4826 * np.median(np.abs(lr - mu))), n_sister=int(len(lr)))


# ------------------------------------------------------------------------------------------ summary
def _roll(x, w=3, need=2):
    """Centred running mean over w frame pairs, NaN where fewer than `need` values are finite."""
    out = np.full(len(x), np.nan)
    h = w // 2
    for t in range(len(x)):
        v = x[max(0, t - h):t + h + 1]
        v = v[np.isfinite(v)]
        if len(v) >= need:
            out[t] = v.mean()
    return out


def _run(mask):
    """Longest run of True (NaN never counts)."""
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def summarize(s, induction_frame, post_end, min_pairs=5):
    """Per trench summaries. Growth rates are per hour (log growth per 10 min frame pair x 6); windows of
    frame PAIRS: pre = both frames before induction, post = both frames in [induction, post_end)."""
    per_h = 60.0 / FRAME_MIN
    pre = slice(0, induction_frame - 1)
    post = slice(induction_frame, post_end - 1)
    out = {}

    def mean_rate(x, w):
        v = x[w]
        return float(np.nanmean(v) * per_h) if np.isfinite(v).sum() >= min_pairs else np.nan

    def slope(x, w):
        v = x[w]; t = np.arange(len(x))[w] * FRAME_MIN / 60.0
        ok = np.isfinite(v)
        if ok.sum() < min_pairs:
            return np.nan
        return float(np.polyfit(t[ok], v[ok] * per_h, 1)[0])

    for nm, w, fr in (("pre", pre, slice(0, induction_frame)), ("post", post, slice(induction_frame, post_end))):
        out[f"{nm}_lin_mlam"] = mean_rate(s["mother_lam"], w)
        out[f"{nm}_lin_mlamv"] = mean_rate(s["mother_lamv"], w)
        out[f"{nm}_lin_blam"] = mean_rate(s["bio_lam"], w)
        out[f"{nm}_lin_blamv"] = mean_rate(s["bio_lamv"], w)
        out[f"{nm}_lin_olam"] = mean_rate(s["other_lam"], w)
        out[f"{nm}_lin_mdiv"] = mean_rate(s["mother_div"], w)
        out[f"{nm}_lin_slope"] = slope(s["bio_lam"], w)
        mL = s["mother_L"][fr]
        out[f"{nm}_lin_mlen"] = float(np.nanmedian(mL)) if np.isfinite(mL).any() else np.nan
        out[f"lin_npairs_{nm}"] = int(np.isfinite(s["mother_lam"][w]).sum())
        # v3 fix, priority 1.2 / 3. `lin_npairs_post` counts pairs with a FINITE MOTHER RATE, and
        # mother_lam is NaN whenever the mother is clipped at the open end, merges, or lyses. Using
        # it as the evaluability gate therefore removes exactly the trenches filled by one long
        # filament or emptied to one or two cells, which is a phenotype filter wearing a quality
        # label. The two populations it conflates are now separate columns and the gate chooses
        # between them per detector.
        out[f"lin_npairs_{nm}_mother"] = int(np.isfinite(s["mother_lam"][w]).sum())
        out[f"lin_npairs_{nm}_bio"] = int(np.isfinite(s["bio_lam"][w]).sum())
        occ = np.zeros(len(s["mother_present"]), dtype=bool)
        if "n_cells" in s:
            occ = np.asarray(s["n_cells"]) >= 1
        out[f"lin_nframes_{nm}_occupied"] = int(np.sum(occ[fr] | np.asarray(s["mother_present"])[fr]))
        if "n_cells" in s:
            nc = np.asarray(s["n_cells"], dtype=float)[fr]
            out[f"{nm}_lin_ncells_med"] = float(np.nanmedian(nc)) if np.isfinite(nc).any() else np.nan
        out[f"lin_mother_frac_{nm}"] = float(np.mean(s["mother_present"][fr]))
        if "mother_clipped" in s:
            # v3: the share of frames where the mother's length is a LOWER BOUND, because she
            # reached the open end. A high value in the post window is a filamentation signature,
            # not a tracking failure, and the length detectors are no longer gated against it.
            out[f"lin_mother_clipped_frac_{nm}"] = float(np.nanmean(
                np.asarray(s["mother_clipped"], dtype=float)[fr]))

    ref_b = np.nanmedian(s["bio_lam"][pre]) if np.isfinite(s["bio_lam"][pre]).sum() >= min_pairs else np.nan
    ref_m = np.nanmedian(s["mother_lam"][pre]) if np.isfinite(s["mother_lam"][pre]).sum() >= min_pairs else np.nan
    ref_o = np.nanmedian(s["other_lam"][pre]) if np.isfinite(s["other_lam"][pre]).sum() >= min_pairs else np.nan
    dv = s["mother_div"][pre] == 1
    divlen = s["mother_L"][:induction_frame - 1][dv]
    ref_dl = np.nanmedian(divlen) if np.isfinite(divlen).sum() >= 2 else np.nan
    rb, rm, ro = _roll(s["bio_lam"])[post], _roll(s["mother_lam"])[post], _roll(s["other_lam"])[post]
    # v3 fix, priority 3.2. Two faults in one line each. A trench whose pre induction baseline is
    # NaN was written as 0 rather than NaN, so a trench that could not be tested entered the
    # screen as an evaluable negative. And a baseline at or below zero makes `_roll(x) <= 0.1 *
    # ref` true for no change at all, because the right hand side is zero or negative: in the
    # published run that accounted for 16 per cent of all firing trenches at the pre registered
    # I_mstall cut. A baseline must now be finite AND above 0.1 per hour for its run to be defined.
    per_h_floor = 0.1 / per_h          # the 0.1 / h floor, in the per frame units ref_* carry
    ok_b = np.isfinite(ref_b) and ref_b > per_h_floor
    ok_m = np.isfinite(ref_m) and ref_m > per_h_floor
    ok_o = np.isfinite(ref_o) and ref_o > per_h_floor
    with np.errstate(invalid="ignore"):
        out["lin_slow_run"] = _run(rb <= 0.5 * ref_b) if ok_b else np.nan
        out["lin_stall_run"] = _run(rb <= 0.1 * ref_b) if ok_b else np.nan
        out["lin_mstall_run"] = (_run((rm <= 0.1 * ref_m) & (ro >= 0.8 * ref_o))
                                 if (ok_m and ok_o) else np.nan)
        out["lin_nodiv_run"] = _run(s["mother_div"][post] == 0)
        # the mother's length held over at least two post frames (the second longest), over her own
        # division length before induction: one frame where she merges with her sister cannot reach it
        mLp = np.sort(s["mother_L"][induction_frame:post_end][np.isfinite(s["mother_L"][induction_frame:post_end])])
        out["lin_filament"] = (float(mLp[-2] / ref_dl) if np.isfinite(ref_dl) and len(mLp) >= 2 else np.nan)
    out["lin_ref_blam"] = float(ref_b * per_h) if np.isfinite(ref_b) else np.nan
    out["lin_ref_mlam"] = float(ref_m * per_h) if np.isfinite(ref_m) else np.nan
    # v3 fix, priority 3.2. ref_o, the pre induction rate of the non mother cells, gates I_mstall
    # and was never written out, so a trench with ref_o NaN received lin_mstall_run = 0 silently
    # and was counted as an evaluable negative. The detector can now require it.
    out["lin_ref_olam"] = float(ref_o * per_h) if np.isfinite(ref_o) else np.nan
    out["lin_ref_divlen"] = float(ref_dl) if np.isfinite(ref_dl) else np.nan
    return out


# ------------------------------------------------------------------------------------------- gauge
def gauge(mch, c, prom=0.28, minw=3):
    """Segmentation check by the projection along the trench: each frame's max over the width, rescaled
    over the whole movie, has one peak per cell. Returns the fractions of cell frames holding exactly one
    peak, none, or several, and the fraction of peaks that fall in no cell."""
    from scipy.signal import find_peaks
    P = mch.max(axis=2).astype(float)
    lo, hi = np.percentile(P, 10), np.percentile(P, 99)
    P = (P - lo) / max(hi - lo, 1e-9)
    one = zero = multi = orphan = npk = 0
    for t in range(P.shape[0]):
        m = int(c["n"][t])
        pk, _ = find_peaks(P[t], prominence=prom, width=minw)
        if m == 0:
            continue
        y0, y1 = c["y0"][t, :m], c["y1"][t, :m]
        inside = np.zeros(len(pk), bool)
        for k in range(m):
            h = (pk >= y0[k]) & (pk <= y1[k])
            inside |= h
            q = int(h.sum())
            one += q == 1; zero += q == 0; multi += q >= 2
        lo_y, hi_y = np.nanmin(y0), np.nanmax(y1)
        span = (pk >= lo_y) & (pk <= hi_y)
        npk += int(span.sum()); orphan += int((span & ~inside).sum())
    tot = max(one + zero + multi, 1)
    return dict(lin_gauge_one=one / tot, lin_gauge_zero=zero / tot, lin_gauge_multi=multi / tot,
                lin_gauge_orphan=orphan / max(npk, 1))

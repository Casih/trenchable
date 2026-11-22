"""Threshold lanes: the one implementation shared by the extractor (lane mode 'threshold') and the lane
review (lanes.py), so the windows the notebook shows are exactly the windows the extractor cuts.

The profile is computed on the 2x max-pooled registered max projection (the same preview the review
draws), as a percentile across the trench grid's x span; a lane is a run above the threshold of at least
MIN_BAND px. Window placement:
  'centred' : the 190 px window centred on the band;
  'anchor'  : window from 10 px behind the row's closed end, 180 px toward the mouth; the closed end is the
              sharper edge of the row's plateau, with rows forced to alternate (closed_end_sides).
Rows split by a dip shorter than MERGE_GAP are rejoined; slivers at the image edge are ignored.
"""
import numpy as np, pandas as pd

TLEN, BMARG, MIN_BAND = 180, 10, 30


def preview_2x(max_projection):
    """2x2 max pooling of a (H, W) image (the lane review's preview)."""
    H2, W2 = max_projection.shape[0] // 2 * 2, max_projection.shape[1] // 2 * 2
    return max_projection[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).max(axis=(1, 3))


def profile(prev, x_first, x_last, pct):
    """(y in full-resolution px, percentile across x_first..x_last per row) from a 2x preview."""
    x0 = (x_first or 0) // 2
    x1 = (x_last // 2 + 1) if x_last is not None else prev.shape[1]
    return np.arange(prev.shape[0]) * 2, np.percentile(prev[:, x0:x1].astype(np.float32), pct, axis=1)


def runs(on):
    out, s = [], None
    for i, v in enumerate(np.r_[on, False]):
        if v and s is None: s = i
        if not v and s is not None: out.append((s, i)); s = None
    return out


REL_LO, REL_HI = 2.0, 99.5   # percentiles of the y profile taken as the FOV's dark floor and its brightest rows
REL_DEFAULT = 0.15           # default lane threshold: this fraction of the way from the floor to the brightest rows


def relative_threshold(prof, frac=REL_DEFAULT):
    """Lane threshold as a fraction of the FOV's own y-profile range (REL_LO..REL_HI percentiles), so that chips of
    different brightness need no retuning. Swept 2026-10-08 on 3,803 FOVs of six chips: one setting of 0.15 gives
    8 regular rows on 89% of FOVs (flat from 0.10 to 0.25), the best single fixed level (900 counts) 83%, because
    the chips' brightest rows range from ~1,900 to ~4,500 counts. Per-chip tuning still reaches 92-99%."""
    lo, hi = np.percentile(prof, REL_LO), np.percentile(prof, REL_HI)
    return float(lo + frac * (hi - lo))


MERGE_GAP = 30     # px: pieces of one row split by a brief dip below the threshold (real gaps between rows are >= 60)
EDGE_MIN = 120     # px: a band touching the top/bottom of the image and shorter than this is a sliver, not a row
EDGE_W = 16        # px (preview pixels): window over which each band edge's sharpness is measured


def closed_end_sides(prof, d):
    """Which edge of each row is its closed end. The closed end abuts the dark wall of its pair, so its edge in
    the y profile is sharp; the mouth fades out through the cells spilling into the feeding channel. Each band's
    evidence = (top edge rise - bottom edge drop) / sum (> 0: top edge sharper, closed end on top = 'low').
    Rows strictly alternate (high, low, high, ...), so one alternating pattern is chosen per FOV by summing the
    evidence (checked against the detector's row pairs on the pilots: 99-100% of rows). A single row uses its own."""
    ev = []
    for _, r in d.iterrows():
        a, b = int(r.band_y0) // 2, int(r.band_y1) // 2
        top = prof[min(a + EDGE_W // 2, len(prof) - 1)] - prof[max(a - EDGE_W // 2, 0)]
        bot = prof[max(b - EDGE_W // 2, 0)] - prof[min(b + EDGE_W // 2, len(prof) - 1)]
        ev.append(float((top - bot) / max(top + bot, 1e-6)))
    ev = np.array(ev)
    if len(ev) == 0: return [], ev
    if len(ev) == 1: return ["low" if ev[0] > 0 else "high"], ev
    pat = ["high" if i % 2 == 0 else "low" for i in range(len(ev))]
    sign = np.array([-1 if s == "high" else 1 for s in pat])
    if (sign * ev).sum() < 0: pat = ["low" if s == "high" else "high" for s in pat]
    return pat, ev


SPLIT_LEN = 280    # px: a band longer than this holds more than one row (merged by debris or spill in the gap)
MIN_PIECE = 120    # px: each piece of a split band must be at least this long (a row is ~140-210 px)


def _split(y, prof, a, b):
    """Split a band longer than SPLIT_LEN at the deepest dip of the (lightly smoothed) profile inside it,
    recursively; each piece must stay at least MIN_BAND long. Returns [(y0, y1), ...]."""
    if b - a <= SPLIT_LEN: return [(a, b)]
    i0, i1 = a // 2, b // 2
    seg = np.convolve(prof[i0:i1], np.ones(5) / 5, mode="same")
    m = MIN_PIECE // 2                         # preview pixels
    if i1 - i0 <= 2 * m: return [(a, b)]
    j = int(np.argmin(seg[m:-m])) + m
    cut = int(y[i0 + j])
    return _split(y, prof, a, cut) + _split(y, prof, cut, b)


def lanes(y, prof, thr, placement="centred", shift=None, H=2304):
    """Threshold rows and their crop windows: band_y0/1, length, centre, placement (low/high/centred),
    mother_y, window_y0/1, long (band longer than the window), off_frame, edge_evidence."""
    raw = []
    for a, b in runs(prof > thr):
        y0, y1 = int(y[a]), int(y[min(b, len(y) - 1)])
        if raw and y0 - raw[-1][1] < MERGE_GAP: raw[-1][1] = y1          # rejoin a row split by a brief dip
        else: raw.append([y0, y1])
    split = []
    for a, b in raw: split += _split(y, prof, a, b)
    raw = split
    rows = [dict(band_y0=a, band_y1=b, length=b - a) for a, b in raw
            if b - a >= MIN_BAND and not ((a <= 2 or b >= H - 2) and b - a < EDGE_MIN)]
    d = pd.DataFrame(rows, columns=["band_y0", "band_y1", "length"])
    h = (TLEN + BMARG) // 2
    d["centre"] = ((d.band_y0 + d.band_y1) // 2).astype(int)
    d["shift"] = [int((shift or {}).get(i, 0)) for i in range(len(d))]
    sides, ev = closed_end_sides(prof, d)
    d["edge_evidence"] = ev
    if placement == "anchor":
        d["placement"] = sides
        mother = [int(r.band_y0) if s == "low" else int(r.band_y1) for s, (_, r) in zip(sides, d.iterrows())]
    else:
        d["placement"] = "centred"; mother = list(d.centre)
    d["mother_y"] = np.array(mother, dtype=int) + d["shift"].values
    d["window_y0"] = np.where(d.placement == "low", d.mother_y - BMARG,
                              np.where(d.placement == "high", d.mother_y - TLEN, d.mother_y - h))
    d["window_y1"] = d.window_y0 + TLEN + BMARG
    d["long"] = d.length > TLEN + BMARG
    d["off_frame"] = (d.window_y0 < 0) | (d.window_y1 > H)
    return d


def fish_preview(fish_dir, fov, channels=("GFP", "RFP", "Cy5", "Cy7")):
    """Max over every fluorescent FISH image of a FOV, each divided by its median (so channels and rounds
    are comparable), 2x max-pooled, float16. Shows where the barcode spots are. None if no FISH files."""
    import glob, os, re, h5py
    acc = None
    for p in glob.glob(os.path.join(fish_dir, f"fov={fov}_config=*_t=*.hdf5")):
        m = re.search(r"config=([^_]+)_t=", p)
        if not m or m.group(1) not in channels: continue
        with h5py.File(p, "r") as h:
            a = h["data"][:].astype(np.float32)
        a /= max(float(np.median(a)), 1.0)
        acc = a if acc is None else np.maximum(acc, a)
    return None if acc is None else preview_2x(acc).astype(np.float16)


MAX_SHIFT = 40   # px (full resolution): the movie-to-FISH shift is within a few px on every chip checked


def register_bounded(live, fish, max_shift=MAX_SHIFT, scale=1):
    """Shift (dy, dx) in full-resolution px such that fish(y, x) ~ live(y - dy, x - dx) (the convention of
    register_live_to_fish), from the phase correlation of two images, searching only shifts up to max_shift.
    The unbounded search picks wrong peaks hundreds of px away on repetitive or blob-ridden fields of view.
    scale = full-resolution px per image px (2 for the 2x previews). Returns (dy, dx, peak_ratio), where
    peak_ratio = best peak / median of the searched window (low = no clear alignment)."""
    a = (live - live.mean()) / (live.std() + 1e-6); b = (fish - fish.mean()) / (fish.std() + 1e-6)
    F = np.fft.fft2(b) * np.conj(np.fft.fft2(a)); F /= np.abs(F) + 1e-9
    c = np.real(np.fft.ifft2(F))
    r = int(np.ceil(max_shift / scale))
    ys = np.r_[0:r + 1, c.shape[0] - r:c.shape[0]]; xs = np.r_[0:r + 1, c.shape[1] - r:c.shape[1]]
    win = c[np.ix_(ys, xs)]
    i, j = np.unravel_index(np.argmax(win), win.shape)
    def sub(v, k):
        if 0 < k < len(v) - 1:
            d = v[k - 1] - 2 * v[k] + v[k + 1]
            return 0.5 * (v[k - 1] - v[k + 1]) / d if d != 0 else 0.0
        return 0.0
    dy = (ys[i] if ys[i] <= r else ys[i] - c.shape[0]) + sub(win[:, j], i)
    dx = (xs[j] if xs[j] <= r else xs[j] - c.shape[1]) + sub(win[i, :], j)
    ratio = float(win[i, j] / (np.median(np.abs(win)) + 1e-9))
    return float(dy * scale), float(dx * scale), ratio


def _xcorr_1d(a, b, r):
    """Shift s (in samples, |s| <= r) maximizing the correlation of b(t) with a(t - s), with sub-sample
    refinement; plus the peak's margin over the next best local maximum (in correlation units)."""
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    n = len(a); sh = np.arange(-r, r + 1)
    c = np.array([np.mean(b[max(0, s):n + min(0, s)] * a[max(0, -s):n - max(0, s)]) for s in sh])
    k = int(np.argmax(c))
    off = 0.0
    if 0 < k < len(c) - 1:
        d = c[k - 1] - 2 * c[k] + c[k + 1]
        off = 0.5 * (c[k - 1] - c[k + 1]) / d if d != 0 else 0.0
    loc = [c[i] for i in range(1, len(c) - 1) if c[i] >= c[i - 1] and c[i] >= c[i + 1] and i != k]
    return float(sh[k] + off), float(c[k]), float(c[k] - max(loc)) if loc else float("nan")


def register_profiles(live, fish, x0=None, x1=None, scale=2, max_dy=40, max_dx=7):
    """Movie-to-FISH shift (dy, dx) in full-resolution px, convention fish(y, x) ~ live(y - dy, x - dx),
    from 1D profiles of two 2x previews: dy from the y profiles (high percentile across the trench grid; rows are
    ~280 px apart, so +-40 px has a single match), dx from the x profiles (high percentile over all rows; trenches
    repeat every 15 px, so dx is searched within +-7 px, half a period). Returns (dy, dx, corr_y, corr_x)."""
    xa = (x0 or 0) // scale; xb = (x1 // scale + 1) if x1 is not None else live.shape[1]
    py_l = np.percentile(live[:, xa:xb], 97, axis=1); py_f = np.percentile(fish[:, xa:xb], 97, axis=1)
    px_l = np.percentile(live[:, xa:xb], 97, axis=0); px_f = np.percentile(fish[:, xa:xb], 97, axis=0)
    dy, cy, _ = _xcorr_1d(py_l, py_f, int(np.ceil(max_dy / scale)))
    dx, cx, _ = _xcorr_1d(px_l, px_f, int(np.ceil(max_dx / scale)))
    return dy * scale, dx * scale, cy, cx


def register_fluor(live, fish, scale=2, max_dy=40, max_dx=7):
    """Movie-to-FISH shift (dy, dx) in full-resolution px (convention fish(y, x) ~ live(y - dy, x - dx)) from the
    movie max projection and the FISH fluorescence max, for chips whose FISH brightfield is blank. Plain (not
    whitened) cross-correlation via FFT of log-compressed, standardized images, read only over |dy| <= max_dy and
    |dx| <= max_dx: trenches repeat every 15 px in x, so x is searched within half a period (shifts measured on
    chips with a usable brightfield are <= ~5 px). x is accurate to ~2 px; y is biased ~5 px (FISH spots sit in a
    different part of the trench than the live cells), so only dx is used. Returns (dy, dx, peak_corr, corr_at_zero)."""
    a = np.log1p(np.clip(live - np.percentile(live, 5), 0, None)); b = np.log1p(np.clip(fish - np.percentile(fish, 5), 0, None))
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    H, W = a.shape
    pa = np.zeros((2 * H, 2 * W)); pb = np.zeros((2 * H, 2 * W)); pa[:H, :W] = a; pb[:H, :W] = b
    c = np.real(np.fft.ifft2(np.fft.fft2(pb) * np.conj(np.fft.fft2(pa)))) / (H * W)   # c[s] = mean b(t + s) a(t)
    ry, rx = int(np.ceil(max_dy / scale)), int(np.ceil(max_dx / scale))
    ys = np.r_[0:ry + 1, 2 * H - ry:2 * H]; xs = np.r_[0:rx + 1, 2 * W - rx:2 * W]
    win = c[np.ix_(ys, xs)]
    i, j = np.unravel_index(np.argmax(win), win.shape)
    sy = ys[i] if ys[i] <= ry else ys[i] - 2 * H; sx = xs[j] if xs[j] <= rx else xs[j] - 2 * W
    def sub(v, k):
        if 0 < k < len(v) - 1:
            d = v[k - 1] - 2 * v[k] + v[k + 1]
            return 0.5 * (v[k - 1] - v[k + 1]) / d if d != 0 else 0.0
        return 0.0
    oy, ox = sub(win[:, j], i), sub(win[i, :], j)
    return float((sy + oy) * scale), float((sx + ox) * scale), float(win[i, j]), float(c[0, 0])


EDGE_DY_BASELINE = -5.0   # px: what fish_dy_from_closed_ends reads on chips known to be aligned in y (rep1, brightfield
                          # dy = 0; two chips agree: -4 to -6). Subtracted from every estimate.
EDGE_DY_MIN_SCORE = 0.8   # estimates scoring below this are not trusted (sparse rows, empty pair partners)


def fish_dy_from_closed_ends(fish, mothers, x_first=None, x_last=None, scale=2, max_dy=70, max_retract=60):
    """Movie-to-FISH dy (full-resolution px, same convention as the brightfield shift) from where the FISH cells end
    at each row's closed end, for chips whose FISH brightfield is blank. Fixed FISH cells slide back from the closed
    end toward the mouth by some distance r, the same in every row; a shift s moves all rows the same way. A row with
    its closed end on top ('low') shows its FISH edge at closed end + s + r, one with its closed end below ('high')
    at closed end + s - r, so rows of both kinds separate s from r. (s, r) is the pair that best lines up the FISH
    y-profile edges (steepest rise for 'low', steepest drop for 'high') with the movie's closed ends.
    mothers = [(mother_y, 'low' | 'high'), ...] from the lane record. Checked by planting known shifts (0, +20, +40,
    -30, +60 px) on rep1: recovered within 1 px after removing EDGE_DY_BASELINE.
    Returns (dy, retraction, score); dy already has EDGE_DY_BASELINE removed; nan when rows of both kinds are missing."""
    x0, x1 = (x_first or 0) // scale, (x_last or fish.shape[1] * scale) // scale
    fp = np.convolve(np.percentile(fish[:, x0:x1].astype(np.float32), 95, axis=1), np.ones(3) / 3, "same")
    g = np.gradient(fp); g = g / (np.abs(g).max() + 1e-9); n = len(g)
    lo = [int(y) // scale for y, s in mothers if s == "low"]; hi = [int(y) // scale for y, s in mothers if s == "high"]
    if not lo or not hi: return float("nan"), float("nan"), float("nan")
    S = np.arange(-int(max_dy // scale), int(max_dy // scale) + 1); R = np.arange(-5, int(max_retract // scale) + 1)
    lo, hi = np.array(lo), np.array(hi)
    def mean_at(idx, sign):
        ok = (idx >= 0) & (idx < n)
        return (sign * g[idx[ok]]).mean() if ok.any() else 0.0
    sc = np.array([[mean_at(lo + s + r, 1) + mean_at(hi + s - r, -1) for r in R] for s in S])
    i, j = np.unravel_index(np.argmax(sc), sc.shape)
    return float(S[i] * scale - EDGE_DY_BASELINE), float(R[j] * scale), float(sc[i, j])


def smooth_dy(fovs, dy, score, half_window=20, min_score=EDGE_DY_MIN_SCORE, min_n=5):
    """Per-FOV dy from the trusted closed-end estimates: the median of those within +-half_window FOVs (FOVs are
    imaged in order, so a stage drift is smooth in FOV number), where at least min_n are near; interpolated from
    the neighbours elsewhere. Single wrong FOVs do not move it (on one chip 6 of 80 trusted estimates are wrong, by
    -55 to +73 px, in stretches with few trusted FOVs). Returns an array aligned with fovs (nan if too few trusted)."""
    fovs, dy, score = np.asarray(fovs), np.asarray(dy, float), np.asarray(score, float)
    ok = np.isfinite(dy) & (score >= min_score)
    if not ok.any(): return np.full(len(fovs), np.nan)
    tf, td = fovs[ok], dy[ok]
    out = np.array([np.median(td[np.abs(tf - f) <= half_window]) if (np.abs(tf - f) <= half_window).sum() >= min_n
                    else np.nan for f in fovs])
    have = np.isfinite(out)
    if not have.any(): return np.full(len(fovs), np.nan)
    return np.interp(fovs, fovs[have], out[have])

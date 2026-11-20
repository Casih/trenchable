"""The closed end of every trench crop, decided lane by lane.

Stage 1 cuts each trench as a crop 190 px long. A lane is one row of one field (file_idx, row_yc), and all
its trenches face the same way. Lanes stage 1 anchors on their closed end (`mother_side` 'low' or 'high',
where the closed end lies in the field) are written with the closed end at LOW y. Lanes added in review as
centred windows (`mother_side` '') are cut symmetrically about the row and not flipped, so their closed end
lies at whichever end the row's closed end lies in the field.

Evidence from the cells. The cell against the closed end stays in place from frame to frame; the cell
nearest the open end is replaced whenever cells are pushed out. For each trench the first and the last row
covered by a mask are followed through the movie and the median frame to frame movement is taken at each
end (`stab_low`, `stab_high`, px). The trench votes for the end that moves less (no vote on a tie). A lane's
vote is the majority of its trenches' votes.

Evidence from the layout. Rows alternate down a field: two rows open into each feeding channel from either
side, and beyond each sits the next row back to back. Adjacent rows therefore face opposite ways and rows
two steps apart face the same way. Steps between neighbouring lanes are the gap between their row centres in
units of the chip's mean single step gap, so a row dropped in review counts as a step.

Decision. Anchored lanes: low, by construction, unless their own trenches clearly vote high AND the field's
alternation also says stage 1 placed the lane the wrong way up (then high, reported). Centred lanes: the
vote when it is clear (at least MIN_VOTES votes, majority at least MIN_STRENGTH); otherwise the alternation
when every reference lane of the field agrees; otherwise the vote if there is one; otherwise undecided ('').
"""
import numpy as np
import pandas as pd

MIN_VOTES = 5            # trench votes for a lane's vote to count as clear
MIN_STRENGTH = 0.7       # majority fraction for a lane's vote to count as clear
EDGE_ROWS = 3            # rows at each crop end where a mask pixel means the cells reach the crop edge
JUMP_PX = 15             # an end row moving this far between frames is a jump (stage 2b flag)


# ------------------------------------------------------------------------------------------ per trench
def end_rows(masks):
    """(first, last), each (T,) int: the first and last crop row covered by any mask, -1 in empty frames."""
    occ = (masks > 0).any(axis=2)
    has = occ.any(axis=1)
    first = np.where(has, occ.argmax(axis=1), -1)
    last = np.where(has, occ.shape[1] - 1 - occ[:, ::-1].argmax(axis=1), -1)
    return first, last


def stability(edge):
    """Median frame to frame movement (px) of an end row series over consecutive frames that both hold a
    cell; NaN with fewer than 3 such pairs."""
    e = np.where(edge >= 0, edge, np.nan).astype(float)
    d = np.abs(np.diff(e))
    d = d[np.isfinite(d)]
    return float(np.median(d)) if len(d) >= 3 else np.nan


def edge_stats(edge):
    """(std, largest jump, number of jumps >= JUMP_PX) of an end row series over the frames holding a cell."""
    v = edge[edge >= 0].astype(float)
    if len(v) < 2:
        return 0.0, 0.0, 0
    dt = np.abs(np.diff(v))
    return float(v.std()), float(dt.max()), int((dt >= JUMP_PX).sum())


def touch(masks, end):
    """Fraction of frames with a mask pixel in the outermost EDGE_ROWS rows at one end ('low' or 'high')."""
    sl = masks[:, :EDGE_ROWS, :] if end == "low" else masks[:, -EDGE_ROWS:, :]
    return float((sl > 0).reshape(len(masks), -1).any(axis=1).mean())


def trench_record(masks):
    """Everything stage 2b needs about orientation for one trench, measured at both ends."""
    first, last = end_rows(masks)
    rec = dict(stab_low=stability(first), stab_high=stability(last),
               touch_low=touch(masks, "low"), touch_high=touch(masks, "high"))
    for end, e in (("low", first), ("high", last)):
        s, mj, nj = edge_stats(e)
        rec[f"edge_std_{end}"], rec[f"edge_max_jump_{end}"], rec[f"n_edge_jumps_{end}"] = s, mj, nj
    return rec


# -------------------------------------------------------------------------------------------- per lane
def _steps(row_yc, typical):
    """Cumulative row steps down a field from the gaps between consecutive lane centres."""
    g = np.diff(np.asarray(row_yc, float))
    return np.concatenate([[0], np.cumsum(np.maximum(1, np.rint(g / typical)))]).astype(int)


def decide(trenches, md):
    """trenches: file_idx, file_trench_idx, stab_low, stab_high (one row per masked trench).
    md: stage 1 trench table (file_idx, file_trench_idx, row_yc, mother_side), every lane of the chip.
    Returns (per trench: file_idx, file_trench_idx, closed_end, closed_end_source; per lane table)."""
    key = ["file_idx", "file_trench_idx"]
    d = trenches[key + ["stab_low", "stab_high"]].merge(md[key + ["row_yc", "mother_side"]], on=key, how="left")
    if d.row_yc.isna().any():
        raise ValueError(f"{int(d.row_yc.isna().sum())} masked trenches have no stage 1 row")
    d["vote"] = np.select([d.stab_low < d.stab_high, d.stab_low > d.stab_high], [1.0, 0.0], np.nan)
    lane_key = ["file_idx", "row_yc"]
    L = (md.groupby(lane_key).agg(mother_side=("mother_side", "first")).reset_index()
         .merge(d.groupby(lane_key).agg(n_trenches=("vote", "size"), n_votes=("vote", "count"),
                                        frac_low=("vote", "mean")).reset_index(), on=lane_key, how="left"))
    L["n_trenches"] = L.n_trenches.fillna(0).astype(int); L["n_votes"] = L.n_votes.fillna(0).astype(int)
    L["anchored"] = L.mother_side.isin(["low", "high"])
    L["vote_end"] = np.select([L.frac_low > 0.5, L.frac_low < 0.5], ["low", "high"], "")
    L["strength"] = np.maximum(L.frac_low, 1 - L.frac_low)
    L["clear"] = (L.n_votes >= MIN_VOTES) & (L.strength >= MIN_STRENGTH)
    # where the closed end lies in the FIELD: anchored lanes from stage 1, centred lanes (never flipped)
    # from a clear vote; these are the references for the alternation
    flip = {"low": "high", "high": "low"}
    L["field_ref"] = np.where(L.anchored, L.mother_side, np.where(L.clear, L.vote_end, ""))
    # gaps alternate short (back to back) and long (across a channel), so the step unit is their MEAN over
    # single steps (gaps within 40% of the median), not the median, which sits in whichever kind is commoner
    gaps = L.sort_values(lane_key).groupby("file_idx").row_yc.diff().dropna()
    med = float(gaps.median()) if len(gaps) else 275.0
    one = gaps[(gaps > 0.6 * med) & (gaps < 1.4 * med)]
    typical = float(one.mean()) if len(one) else med
    L = L.sort_values(lane_key).reset_index(drop=True)
    L["step"] = 0
    for f, g in L.groupby("file_idx"):
        L.loc[g.index, "step"] = _steps(g.row_yc.values, typical)
    alt, alt_n, alt_agree = [], [], []
    for f, g in L.groupby("file_idx", sort=False):
        st, ref = g.step.values, g.field_ref.values
        for i in range(len(g)):
            pr = [ref[j] if (st[j] - st[i]) % 2 == 0 else flip[ref[j]]
                  for j in range(len(g)) if j != i and ref[j] in flip]
            if not pr:
                alt.append(""); alt_n.append(0); alt_agree.append(np.nan); continue
            lo = sum(p == "low" for p in pr)
            alt.append("low" if 2 * lo > len(pr) else "high" if 2 * lo < len(pr) else "")
            alt_n.append(len(pr)); alt_agree.append(max(lo, len(pr) - lo) / len(pr))
    L["alt_field"] = alt; L["alt_n"] = alt_n; L["alt_agree"] = alt_agree
    # crop coordinates: an anchored crop holds its closed end at low y when stage 1 had the side right
    end, src = [], []
    for r in L.itertuples():
        if r.anchored:
            wrong = r.clear and r.vote_end == "high" and r.alt_field == flip[r.mother_side]
            end.append("high" if wrong else "low"); src.append("stage1_overruled" if wrong else "stage1")
        elif r.clear:
            end.append(r.vote_end); src.append("vote")
        elif r.alt_field and r.alt_agree == 1.0:
            end.append(r.alt_field); src.append("alternation")
        elif r.vote_end:
            end.append(r.vote_end); src.append("weak_vote")
        else:
            end.append(""); src.append("undecided")
    L["closed_end"] = end; L["closed_end_source"] = src
    # does the decision agree with the layout? (crop side of the alternation prediction)
    alt_crop = np.where(L.anchored, np.where(L.alt_field == L.mother_side, "low",
                                             np.where(L.alt_field == "", "", "high")), L.alt_field)
    L["agrees_alternation"] = np.where(alt_crop == "", np.nan, (alt_crop == L.closed_end).astype(float))
    L["agrees_vote"] = np.where(L.vote_end == "", np.nan, (L.vote_end == L.closed_end).astype(float))
    T = d[key + ["row_yc"]].merge(L[lane_key + ["closed_end", "closed_end_source"]], on=lane_key, how="left")
    return T[key + ["closed_end", "closed_end_source"]], L


def summary(L):
    """One line per lane class: counts by decision source, and agreement with each kind of evidence."""
    out = []
    for nm, s in (("anchored", L.anchored), ("centred", ~L.anchored)):
        q = L[s & (L.n_trenches > 0)]
        if not len(q):
            continue
        src = q.closed_end_source.value_counts().to_dict()
        out.append(f"{nm} lanes {len(q):,} ({int(q.n_trenches.sum()):,} trenches): sources {src}; "
                   f"vote agrees {np.nanmean(q.agrees_vote):.1%} of {int(q.agrees_vote.notna().sum()):,}, "
                   f"alternation agrees {np.nanmean(q.agrees_alternation):.1%} of {int(q.agrees_alternation.notna().sum()):,}; "
                   f"clear votes {int(q.clear.sum()):,}, median strength {q.strength.median():.2f}")
    return out


# ------------------------------------------------------------------------------------------- readers
def closed_low(a, closed_end):
    """A crop, mask or label movie (..., Y, X) with the trench's closed end at low y: flipped along y when
    the closed end is at high y. Every stage after 2b reads crops and masks through this."""
    return a[..., ::-1, :] if closed_end == "high" else a


def closed_end_of(qc_parquet, file_idx=None):
    """{file_trench_idx: closed_end} for one field (or {(file_idx, file_trench_idx): closed_end} for the
    chip) from a stage 2b table."""
    import pandas as pd
    cols = ["file_idx", "file_trench_idx", "closed_end"]
    filt = [("file_idx", "==", int(file_idx))] if file_idx is not None else None
    d = pd.read_parquet(qc_parquet, columns=cols, filters=filt)
    if file_idx is not None:
        return dict(zip(d.file_trench_idx.astype(int), d.closed_end))
    return dict(zip(zip(d.file_idx.astype(int), d.file_trench_idx.astype(int)), d.closed_end))

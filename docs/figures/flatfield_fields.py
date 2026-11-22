"""How many fields of view the FISH illumination correction needs.

measure: for each chip, hold out a fixed set of fields, fit the 3x3 correction on N other fields
         (several random draws per N), apply it to the held out fields, call bits and decode.
plot:    left, the fitted factors of one FISH image from one field and from the whole chip;
         right, decoded trenches in the held out fields against the number of fields in the fit.

  python flatfield_fields.py measure --signals NAME=dir [NAME=dir ...] --codebook cb.tsv \
         --label-column label --out flatfield_fields.json
  python flatfield_fields.py plot --data flatfield_fields.json --out flatfield_fields.png
"""
from __future__ import annotations
import argparse, glob, json
import numpy as np, pandas as pd

CHANNELS = ("GFP", "Cy5", "Cy7"); ROUNDS = 10; GRID = 3
SIZES = (1, 2, 5, 10, 20, 50, 100, 200)


def measure(args):
    from trenchable import rebit_v3 as R, decode as D
    from trenchable.fish_link import bits_from_signals, encode_barcode
    cols = R.bitcols(None, CHANNELS, ROUNDS); n = len(cols)
    order = D.resolve_order("marlin", len(CHANNELS), ROUNDS)
    cb, exact = D.load_codebook(args.codebook, args.barcode_column, args.label_column, [], order)
    lab = cb[args.label_column].to_numpy()
    rng = np.random.default_rng(args.seed)
    out = {"grid": GRID, "chips": {}}

    def decoded(frames, ff):
        tot = 0
        for d in frames:
            src = R.apply_flatfield(d, ff, cols) if ff is not None else d
            bits, _ = bits_from_signals(src, list(CHANNELS), ROUNDS, block_grid=2, min_per_block=120,
                                        frame_h=R.FRAME_H, frame_w=R.FRAME_W)
            ham, _, uq, _ = D.decode(D.pack([encode_barcode(r) for r in bits], n), exact, lab, n)
            tot += int(((ham == 0) | ((ham == 1) & uq)).sum())
        return tot

    for spec in args.signals:
        name, folder = spec.split("=", 1)
        files = np.array(sorted(glob.glob(f"{folder}/linked_fov*.parquet")))
        perm = rng.permutation(len(files))
        held, pool = files[perm[:args.held_out]], files[perm[args.held_out:]]
        frames = [pd.read_parquet(p) for p in held]
        frames = [d for d in frames if len(d) >= 2]
        res = {"n_fields": int(len(files)), "held_out": len(frames),
               "held_out_trenches": int(sum(len(d) for d in frames)),
               "no_correction": decoded(frames, None), "fits": []}
        for size in [s for s in SIZES if s <= len(pool)] + [len(pool)]:
            for draw in range(1 if size == len(pool) else args.draws):
                pick = rng.choice(pool, size, replace=False).tolist()
                ff = R.estimate_flatfield(pick, cols, GRID)
                res["fits"].append({"fields": size, "trenches": ff["n_trenches"], "decoded": decoded(frames, ff)})
                print(name, res["fits"][-1], "no correction", res["no_correction"], flush=True)
        one = R.estimate_flatfield([pool[0]], cols, GRID)
        every = R.estimate_flatfield(files.tolist(), cols, GRID)
        res["maps"] = {c: {"one": one["factors"][c], "all": every["factors"][c]} for c in cols}
        out["chips"][name] = res
    json.dump(out, open(args.out, "w"), indent=1)


def plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    data = json.load(open(args.data)); g = data["grid"]
    ink, muted, grid_c = "#0b0b0b", "#52514e", "#e4e3df"
    series = ["#2a78d6", "#eb6834"]
    cmap = LinearSegmentedColormap.from_list("div", ["#184f95", "#86b6ef", "#f0efec", "#f0a585", "#b8431a"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": muted, "axes.labelcolor": ink,
                         "xtick.color": muted, "ytick.color": muted, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(9.6, 3.5), facecolor="white")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.42, left=0.055, right=0.955,
                             bottom=0.17, top=0.9)
    left = outer[0].subgridspec(1, 3, width_ratios=[1, 1, 0.06], wspace=0.12)

    chip = args.map_chip or next(iter(data["chips"]))
    m = data["chips"][chip]["maps"][args.bit]
    norm = LogNorm(0.25, 4.0)
    for k, (key, label) in enumerate([("one", "fitted on 1 field"),
                                      ("all", f"fitted on {data['chips'][chip]['n_fields']} fields")]):
        ax = fig.add_subplot(left[k])
        a = np.array(m[key]).reshape(g, g)
        im = ax.imshow(a, cmap=cmap, norm=norm, aspect="auto")
        for i in range(g):
            for j in range(g):
                ax.text(j, i, f"{a[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                        color="white" if (a[i, j] > 2.2 or a[i, j] < 0.5) else ink)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("x in the camera frame" if k == 0 else "")
        if k == 0:
            ax.set_ylabel("y in the camera frame")
        ax.text(0, 1.03, label, transform=ax.transAxes, color=ink, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(.5, g - 1), minor=True); ax.set_yticks(np.arange(.5, g - 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
    cax = fig.add_subplot(left[2])
    cb = fig.colorbar(im, cax=cax, ticks=[0.25, 0.5, 1, 2, 4]); cb.outline.set_visible(False)
    cax.set_yticklabels(["0.25", "0.5", "1", "2", "4"]); cax.minorticks_off()
    cb.set_label("block median / run median", color=ink)

    ax = fig.add_subplot(outer[1])
    ax.axhline(100, color=muted, lw=1, ls=(0, (4, 3)))
    ax.axhspan(0, 100, color="#f4f3ef", zorder=0)
    ax.text(0.03, 106.0, "correction helps", color=muted, ha="left", va="bottom", fontsize=8.5,
            transform=ax.get_yaxis_transform())
    ax.text(0.5, 47.5, "correction costs decodes", color=muted, ha="center", va="bottom", fontsize=8.5,
            transform=ax.get_yaxis_transform())
    for c, (name, r) in zip(series, data["chips"].items()):
        f = pd.DataFrame(r["fits"]); f["rel"] = 100 * f.decoded / r["no_correction"]
        med = f.groupby("fields").rel.median()
        ax.scatter(f.fields, f.rel, s=14, color=c, alpha=0.35, linewidths=0, zorder=2)
        ax.plot(med.index, med.values, color=c, lw=2, marker="o", ms=4.5, mec="white", mew=1, zorder=3, label=name)
        ax.annotate(f"{med.values[-1] - 100:+.0f}%", (med.index[-1], med.values[-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=ink, annotation_clip=False,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200, 500])
    ax.set_xticklabels(["1", "2", "5", "10", "20", "50", "100", "200", "500"]); ax.minorticks_off()
    ax.set_ylim(45, 112)
    ax.set_xlabel("fields of view used to fit the correction")
    ax.set_ylabel("decoded trenches, % of no correction")
    ax.grid(axis="y", color=grid_c, lw=0.8); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", handlelength=1.6, bbox_to_anchor=(1.0, 0.08))
    fig.text(0.008, 0.955, "a", fontsize=12, fontweight="bold", color=ink)
    fig.text(0.545, 0.955, "b", fontsize=12, fontweight="bold", color=ink)
    fig.savefig(args.out, dpi=200, facecolor="white")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("measure")
    a.add_argument("--signals", nargs="+", required=True, help="NAME=<fish_signals folder>")
    a.add_argument("--codebook", required=True); a.add_argument("--barcode-column", default="barcode")
    a.add_argument("--label-column", required=True); a.add_argument("--out", required=True)
    a.add_argument("--held-out", type=int, default=20); a.add_argument("--draws", type=int, default=5)
    a.add_argument("--seed", type=int, default=0)
    b = sub.add_parser("plot")
    b.add_argument("--data", required=True); b.add_argument("--out", required=True)
    b.add_argument("--bit", default="Cy5_t1"); b.add_argument("--map-chip", default=None)
    args = ap.parse_args()
    (measure if args.cmd == "measure" else plot)(args)


if __name__ == "__main__":
    main()

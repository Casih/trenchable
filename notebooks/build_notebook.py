"""Writes notebooks/run_pipeline.ipynb, the stage by stage run sheet. Edit the text here and run

    python notebooks/build_notebook.py

The notebook is written without outputs."""
import os

import nbformat as nbf

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))


def run_cells(stage, extra=""):
    """inputs and outputs -> the command -> run it."""
    code(f'RUN.io("{stage}")')
    code(f'print(RUN.command("{stage}"{extra}))')
    code(f'RUN.run("{stage}"{extra})')


# ============================================================================ intro
md(r"""
# trenchable: run sheet

This notebook takes one mother machine movie from the raw file to tables of per trench measurements, one stage at a
time. After each stage it shows the checks that were built for that stage and says how to read them.

**How to use it.** Set `CONFIG` in the first code cell and go down the notebook. Every stage has the same steps:

1. **what it does**, in words;
2. **inputs and outputs**: `RUN.io(stage)` lists what the stage reads and writes, whether each is on disk, and when it
   last changed;
3. **the command**: `print(RUN.command(stage))` prints the terminal command, and under it the script it runs. Paste the
   first line into a terminal, or run the next cell;
4. **run**: `RUN.run(stage)` runs it from the cell and shows its output. `RUN.run(stage, wait=False)` starts it in the
   background instead; follow it with `RUN.log(stage)`;
5. **check**: the stage's tables and pictures, with what to look for.

A stage skips work that is already on disk, so running a cell twice costs nothing and a stopped run resumes where it
left off. `force=True` recomputes.

**Order.** extract (pilot, check the rows, full extraction, review) → align (FISH only) → qc → segment (GPU) →
mask_qc → features → lineage_calibrate → lineage → fish_signals and fish_bits (FISH only) → decode (codebook only) →
tables. The FISH stages need only `qc`, so on a cluster they can run beside segmentation.

**How long.** One field of view (about 2,000 trenches cut, 1,200 usable, 73 frames) with 8 CPUs and one GPU takes
26 min: extract 2 min, segment 2 min, mask_qc 1 min, features 19 min, everything else under a minute each. Five fields
take about 35 min, since features runs one field per CPU.
""")

md(r"""
## Words used here

| term | meaning |
|---|---|
| field of view (FOV) | one camera position on the chip |
| trench | one narrow dead end channel holding one lineage of cells; the unit of measurement |
| row | one horizontal line of trenches across a field, all at the same height. Rows come in back to back pairs: the closed ends of the two rows face each other across a thin dark wall. The code also calls a row a "lane" |
| closed end / mouth | the back of a trench, where the oldest cell (the mother) sits / the open end, facing a feeding channel |
| crop window | the stretch in y that is cut out for every trench of a row; each trench's crop is that stretch by the trench width |
| y profile | the brightness of the image along y: for every y, a high percentile of the brightness across the trench positions. Rows show up as plateaus |
| key | `file_idx` (the field of view) and `file_trench_idx` (the trench within it) identify a trench in every file |
| fate | how far a trench got through the pipeline and where it stopped (`nb.fates`) |
""")

md(r"""
## Setup

`CONFIG` is the run's config file: copy `config.example.yaml`, set `movie` and `output_dir` (and `fish_dir` and
`codebook` if you have them), and point `CONFIG` at the copy.
""")
code(r"""
import sys
print(sys.executable)        # should be the python of the environment trenchable is installed in
""")
code(r"""
CONFIG = "config.yaml"          # <- your config file

from trenchable import nb, lanes as LN
import pandas as pd
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 110)
%matplotlib inline

RUN = nb.Run(CONFIG)
KEY = RUN.key                # the name every view below takes
FOV, TRENCH = None, None     # the field and trench the single trench views draw; None picks a kept trench
RUN
""")
md("**Where the run stands.** One line per stage: whether it applies to this config and what it has written so far. "
   "Come back to this cell at any time.")
code("RUN.status()")

# ============================================================================ extract
md(r"""
## 1. extract: cut out the trenches

**What happens.** For each field of view the extractor aligns the movie frames to each other (drift), finds the x
position of every trench, finds the rows from the y profile, places a crop window on each row, and cuts each trench's
crop from every frame. With FISH it also measures how far the FISH images sit from the movie. Per field it writes a
record of its rows and windows (`kymograph/lanes/lanes_fov<N>.json`) and a picture of the movie
(`lanes/preview_fov<N>.npz`); the review below draws on these.

**The settings that matter** are in the `extract` section of the config:

| setting | meaning | default |
|---|---|---|
| `trench-len-y`, `back-margin` | crop length toward the mouth, and how far behind the closed end it starts (px) | 180, 10 |
| `trench-width-x`, `chip-period` | crop width and the trench pitch (px) | 13, 15 |
| `lane-rel` | the y profile level above which there is a row, as a fraction of the way from the field's dark floor to its brightest rows | 0.15 |
| `lane-threshold` | a fixed level instead (counts); replaces `lane-rel` when set | not set |
| `lane-pct` | which percentile across the trench positions makes the y profile; 97 to 99 also finds sparsely filled rows | 97 |
| `lane-placement` | `anchor`: the window starts `back-margin` behind the row's closed end and runs toward the mouth, which keeps the mother and trims cells spilling out of the mouth. `centred`: the window is centred on the row | anchor |

Rows have to be right **before** everything is cut, so this stage is three steps: a pilot on a few fields (records
and pictures only, about a minute), a check of the rows on it, then the full extraction.
""")
code('RUN.io("extract")')
md("**1a. Pilot**: row records and pictures for the first fields, nothing cropped.")
code('print(RUN.command("extract", pilot=True, fovs="first:5"))')
code('RUN.run("extract", pilot=True, fovs="first:5")')
md(r"""
**1b. Check the rows on the pilot.**

* `LN.check_settings(KEY)`: one line per field. `lanes` is the number of rows the settings find and `rows_detected`
  the number an independent detector finds; `agree_with_rows` is true when every crop window holds one detected row and
  every detected row sits in a window. `off_frame` counts windows that run off the image. It prints the usual number of
  rows and the fields that differ: those are the ones to look at.
* `LN.sheet(KEY)`: every field with its crop windows in blue and the detected rows as ticks at the left. A red title
  means the two disagree. **What good looks like:** one blue window on every bright band, starting at the dark wall
  between a pair of rows, the same number of rows on every complete field.
* `LN.show(KEY, fov)`: one field large, with its y profile at the right and the threshold as a line. If rows are missed,
  the threshold line sits above their plateau: lower `lane-rel`. If one window spans two rows, raise it.

A field at the edge of the trench area has fewer rows; that is expected and needs no correction.
""")
code("LN.settings(KEY)             # the row settings in force (from the config, or saved below)")
code("nb.view(LN.check_settings, KEY, trench=False)")
code("nb.view(LN.sheet, KEY, trench=False)            # page=1, 2, ... for more fields")
code("nb.view(LN.show, KEY, FOV if FOV is not None else LN.fovs(KEY)[0], trench=False)")
md(r"""
**Changing the settings.** Either edit the `extract` section of the config, run the Setup cell again so the notebook reads it, and run the pilot
again with `force=True`; or try values
here: `LN.tune(KEY, fov)` puts them on sliders beside the y profile (needs `ipywidgets`), and
`LN.set_threshold(...)` saves them for this run in `kymograph/lanes/settings.json`. Saved settings take the place of
the config's when extract runs, so what you checked is what gets cut; `RUN.command("extract")` shows them.
""")
code(r"""
# LN.tune(KEY, LN.fovs(KEY)[0])                                                   # sliders (ipywidgets)
# LN.set_threshold(KEY, rel=0.15, pct=97, placement="anchor")       # or save values directly; a fixed level: LN.set_threshold(KEY, 1350)
""")
md("**1c. Full extraction** with those settings, on the fields named by `fovs` in the config (default: all).")
code('print(RUN.command("extract"))')
code('RUN.run("extract")')
code('RUN.io("extract")')
md(r"""
**1d. Review.** `LN.summary(KEY)` counts the rows that carry a flag and lists the fields worth a look, worst first.
The flags:

| flag | meaning |
|---|---|
| `uncovered_band` | a bright band that no window covers: those trenches are not cropped |
| `duplicate_window` | two windows overlap by more than 100 px: the same trenches are cropped twice |
| `two_bands` | one window holds two bright bands with a dark gap: it straddles the wall between two rows |
| `cuts_closed_end` | the window misses the closed end found in the image, so the mother would be cut |
| `off_frame` | the window runs off the image |
| `overlap` | the window overlaps another row's window by more than 40 px |

The flags only catch what they were written for, so `LN.spot_check(KEY)` also names a few unflagged fields to look at.
`LN.browse(KEY)` steps through fields with buttons (needs `ipywidgets`): OK, own settings for one field, dismiss rows.
Without widgets, `LN.drop_rows(KEY, fov, [2, 5])` dismisses rows 2 and 5 of a field (0 = top) and
`LN.use_bands(KEY, fov, thr=...)` gives one field its own threshold.
""")
code("todo = nb.view(LN.summary, KEY, trench=False); todo")
code("nb.view(LN.spot_check, KEY, trench=False)")
code(r"""
# LN.browse(KEY)                         # step through the fields (ipywidgets)
# LN.drop_rows(KEY, 3, [0])              # dismiss the top row of field 3
# LN.mark_reviewed(KEY, 3, note="edge of the trench area")
""")
md(r"""
**1e. Cut corrected fields again.** `LN.overrides(KEY)` lists the corrections and whether they are in the crops yet
(`applied`). `RUN.recut()` extracts again only the fields with a correction waiting and merges them into the trench
table. With no corrections there is nothing to do.

**Finish the review and the recut before going on.** Later stages skip fields they have already done, so a field cut
again after `qc` or `segment` keeps its old masks and features unless those stages are run again with `force=True`.
""")
code("nb.view(LN.overrides, KEY, trench=False)")
code("RUN.recut()")

# ============================================================================ align
md(r"""
## 2. align: movie to FISH registration  *(FISH only)*

**Why.** Each trench's FISH signal is read at its crop window moved by the field's **movie to FISH shift**: how far the
FISH images sit from the movie. extract measures it by matching the movie to the first FISH brightfield image. When
that brightfield is blank or the stage moved between the movie and FISH, the measurement is wrong, and because
trenches repeat every `chip-period` pixels a few pixels of error in x reads the barcode of the neighbouring trench.

**How the shift is decided.** With a usable brightfield the measured shift is kept unless it is implausibly large.
Otherwise x is measured from the FISH fluorescence itself, and y from the closed ends of the rows: fixed cells sit the
same distance from the wall in the row above it and the row below it, so a y shift makes one gap larger and the other
smaller. Estimates are smoothed along the field number, because fields are imaged in order and a stage drift changes
slowly.

**What to look for.** `nb.fish_alignment` says **OK** when every field's shift on record agrees with the check within
2 px; otherwise it lists the fields that differ. In the trend plot, points inside the green band read as aligned. In
the overlay (magenta movie, green FISH, dotted lines at the movie's closed ends) the FISH spots should sit inside the
trenches, which then look white. With `align: {apply: true}` in the config (the default) the corrected shifts are
written into the trench table, and the crops are left untouched.
""")
if True:
    run_cells("align")
code("nb.view(nb.fish_alignment, KEY, trench=False)")
code("nb.view(nb.fish_alignment_plot, KEY, trench=False)")
code("nb.view(nb.fish_overlay, KEY, FOV if FOV is not None else LN.fovs(KEY)[0], trench=False)")

# ============================================================================ qc
md(r"""
## 3. qc: score every crop and list the usable trenches

**What happens.** Each crop is scored for what it holds, and a trench goes on to segmentation only if it passes every
criterion. `nb.criteria_table` lists them with the thresholds from the `usable` section of the config and how many
trenches each one fails (a trench can fail several):

| metric | what it measures |
|---|---|
| `pre_maxP` | occupancy: the fraction of the crop's length that holds bright pixels, taken over the best run of five consecutive frames of the first window (by the weakest frame of the run). Low = empty or nearly empty trench |
| `bimodality`, `n_peaks_above_06` | the brightness profile across the crop width: `bimodality` is how far its two sides rise above its middle, `n_peaks_above_06` how many separate stretches exceed 0.6 of its maximum. Two peaks = two columns of cells, usually a crop sitting between two trenches |
| `edge_dominant` | 1 when the brightest column is within 2 px of the crop's edge: the crop is off centre |
| `x_centroid_std` | how much the centre of brightness moves sideways from frame to frame (px) |
| `fish_n_bits_above` | with FISH: how many of the FISH images show signal at this trench. A trench with too few cannot be decoded, so it is not segmented |

**What to look for.** In `extraction_qc_distributions.png` each panel is one metric with its threshold; a healthy chip
has a clear main population on the passing side. The field map colours every trench by its fate: grey trenches (not
usable) should be scattered or follow an obviously empty region, not fill whole rows. A whole row of grey usually
means its crop window is misplaced: go back to the row review. The mosaic rebuilds the camera frame from the stored
crops, so overlapping or misplaced crops are visible directly.
""")
run_cells("qc")
code("nb.view(nb.stage1_table, KEY, trench=False)")
code("nb.view(nb.criteria_table, KEY, trench=False)")
code("nb.view(nb.stage1_images, KEY, trench=False)")
md("With FISH, every trench's FISH position should follow its crop window (both differences below should be 0):")
code("nb.view(nb.fish_windows_check, KEY, trench=False)")
md("One field: its rows and what happened to their trenches, the map coloured by fate, and the frame rebuilt from the crops.")
code("fov = FOV if FOV is not None else nb.resolve(KEY)[0]\nnb.view(nb.fov_rows, KEY, fov, trench=False)")
code("nb.view(nb.fov_map, KEY, fov, trench=False)")
code("nb.view(nb.fov_mosaic, KEY, fov, trench=False)")
md(r"""
**One trench.** Where its crop sits, the kymograph (brightest pixel across the width against time: growth shows as
diagonal streaks running toward the mouth), the crop at selected frames, and its scores against the thresholds.
`nb.pick(KEY, "not usable")` samples trenches with a given fate to look at.
""")
code("nb.view(nb.stage1_trench, KEY, FOV, TRENCH)")
code('nb.pick(KEY, "not usable", n=5)')

# ============================================================================ segment
md(r"""
## 4. segment: Cellpose masks  *(GPU)*

Cellpose (`bact_fluor_cp3` by default) on every usable trench, every frame. Settings are in the `segment` section;
`cellpose-diam` is the cell diameter in pixels the model rescales to and is the one to change for a different
magnification. On several GPUs, start one `--shard i --n-shards n` per GPU (see the README). The check of the masks is
the next stage.
""")
run_cells("segment")

# ============================================================================ mask_qc
md(r"""
## 5. mask_qc: focus, mask quality, and which end is closed

**What happens.** Each segmented trench gets a verdict, and the closed end of every row is decided (from which end of
the crop the cells stay put at), so that every later stage counts cells from the closed end.

| verdict | meaning | kept |
|---|---|---|
| `clean` | nothing flagged | yes |
| `flag_intensity` | in some frame, bright pixels are not covered by any mask: a cell Cellpose missed or covered only in part | yes |
| `flag_dip` | the cell count drops and is back within 5 frames (3, 2, 3): a cell missed for a few frames. A division (3, 4) or a lasting loss is not flagged | yes |
| `flag_mother_edge` | the edge of the cell at the closed end jumps between frames (by 30 px or more): the mother was missed in some frames | yes |
| `drop_outoffocus` | the focus score is below `mask_qc.focus-cutoff`: too blurred to segment reliably | no |
| `drop_cropped` | cells reach either end of the crop (its outermost 3 pixel rows) in at least half the frames: the trench is not wholly inside its window | no |
| `drop_unoriented` | the closed end could not be decided | no |

"Kept" is the `keep` column of the final table; dropped trenches stay in the table with `keep` false.

**What to look for.** The focus score is normalised by brightness, so its histogram should show one main population
right of the cutoff; a second population at the left is trenches that lost focus, usually whole fields or one side of a field; the per field plot shows which.
The cutoff was set on one microscope: if the line cuts through the main population, change `mask_qc.focus-cutoff`.
Many `drop_cropped` means the crop windows are too short or misplaced. The galleries show the worst and the
borderline trenches of each kind; the borderline out of focus gallery is the one that tells you whether the cutoff is
in the right place.
""")
run_cells("mask_qc")
code("nb.view(nb.maskqc_table, KEY, trench=False)")
code("nb.view(nb.focus_hist, KEY, trench=False)")
code("nb.view(nb.focus_by_fov, KEY, trench=False)")
code("nb.view(nb.maskqc_images, KEY, trench=False)")
md("**One trench**: the masks over the crop at selected frames, the cells segmented per frame, and its scores.")
code("nb.view(nb.stage2_trench, KEY, FOV, TRENCH)")
code('nb.pick(KEY, "focus", n=5)')

# ============================================================================ features
md(r"""
## 6. features: measure every cell

38 shape and intensity measurements per cell per frame, with the cells of a trench ordered from the closed end
(position 0 is the mother). The output is one file per field, `features/features_<fov>.h5`, with dataset `X` of shape
(trench, position, frame, feature). This is the slowest stage; on a cluster run it as an array (README, "Larger runs").

With `extra_channels` set in the configuration, three more values per cell are added for each extra channel
(`<channel>_mean_intensity`, `_max_intensity`, `_std_intensity`), measured inside the same cell outlines.

**What to look for.** `nb.features_check` should report one file per segmented field and lists the feature names.
In the single trench view, length (`axis_major_length`) of position 0 should rise and fall as a sawtooth: growth,
then division. The black bars are the values the per trench table will keep for each window.
""")
run_cells("features")
code("nb.view(nb.features_check, KEY, trench=False)")
code("nb.view(nb.stage3_trench, KEY, FOV, TRENCH)")

# ============================================================================ lineage
md(r"""
## 7. lineage_calibrate and lineage: track cells, measure growth

**What happens.** `lineage_calibrate` fits the tracker's priors on this chip (how much length a mask loses at its
ends, the usual growth per frame). `lineage` then links cells between consecutive frames in every trench, calling
divisions, and writes per trench: growth rate of the mother (`*_lin_mlam`) and of the whole trench (`*_lin_blam`) per
hour, division rate, and tracking quality.

**What to look for.**

* `nb.lineage_table`: `status_ok` should be nearly all trenches, and `orient_ok` (the closed end decided by mask_qc
  is also the steadier end for the tracker) close to 1. The histogram shows how many frame pairs each trench
  contributes; a trench with few pairs has a noisy growth rate.
* `nb.growth_summary`: the median growth rate and the doubling time it corresponds to. Compare it with what you know
  about your strain and medium; a value far off usually means the wrong `timing.frame_interval_min`.
* `nb.tracker_quality`: the rates of lost, appeared and merged cells per frame pair, and the cost of the linking. These
  rise in trenches that filament or lyse, so they are recorded for your analysis and not used as a filter here.
* The single trench panel shows the tracking itself: crops at the top, tracked cells under them (a fork is a division,
  ×, + and ○ mark a lost cell, an appeared cell and two cells read as one), then the mother's length with her
  divisions, and the growth rates. Look at a handful: forks should sit where the crops show a cell splitting.
""")
run_cells("lineage_calibrate")
run_cells("lineage")
code("nb.view(nb.lineage_table, KEY, trench=False)")
code("nb.view(nb.growth_summary, KEY, trench=False)")
code("nb.view(nb.tracker_quality, KEY, trench=False)")
code("nb.view(nb.stage3b_trench, KEY, FOV, TRENCH)")

# ============================================================================ FISH
md(r"""
## 8. fish_signals and fish_bits: read the barcode  *(FISH only)*

**What happens.** `fish_signals` takes, for every usable trench and every FISH image (channel × round), the brightest
pixel in a box at the trench. `fish_bits` corrects the uneven illumination of each image across the field and then
calls each bit on or off by splitting the signals of nearby trenches into a dim and a bright population.
The illumination correction is fitted from the trenches of the whole run, so it needs many of them. With fewer than
`fish.flatfield_min_per_block` trenches per block (2,000 by default, about 18,000 trenches in all) it is skipped and the
log says so. On small runs the correction costs decoded trenches, because the median of a block then follows which
barcodes happen to sit there.

**What to look for.** `nb.bit_balance` shows how often each bit is called on, per channel and round, beside how often
the codebook has it on (dashed). The two should run together. A round where a channel is called on far too often or
almost never is a round that imaged badly, and it costs one bit in every barcode. In the single trench view the left
panel is the signals, one cell per channel and round, with the called bit written in each: on bits should be clearly brighter than off bits.
""")
run_cells("fish_signals")
run_cells("fish_bits")
code("nb.view(nb.bit_balance, KEY, trench=False)")

# ============================================================================ decode
md(r"""
## 9. decode: match barcodes to the codebook  *(codebook only)*

**What happens.** Each called barcode is matched to the nearest codeword within two bits. The `gate` column says how:

| gate | meaning | accepted as `decoded` |
|---|---|---|
| `H0` | exact match | yes |
| `H1` | one bit off, and every codeword at that distance names the same label | yes |
| `H1_tied` | one bit off, but codewords of different labels are equally near | no |
| `H2u` | two bits off, one candidate label | only with `decode.allow_unique_hamming2: true`; much less reliable than H1 |
| `none` | nothing within two bits | no |

**What to look for.** `nb.decode_table` gives the split. H0 should be the largest accepted class; a decode dominated
by H1 and H2u with little H0 points at a bad bit (see the bit balance above) or at the wrong `codebook.bit_order`. If
almost nothing matches, check `bit_order` first: it says which codebook bit each imaged bit (channel by channel, round
by round) reads. The single trench view lists every codeword within two bits of the called barcode, with the
differing bits in red.
""")
run_cells("decode")
code("nb.view(nb.decode_table, KEY, trench=False)")
code("nb.view(nb.hamming_plot, KEY, trench=False)")
code("nb.view(nb.stage4_trench, KEY, FOV, TRENCH)")

# ============================================================================ tables
md(r"""
## 10. tables: one row per trench, one row per trench per frame

**What happens.** Each feature is pooled over all cells and frames of a window and reduced to one number per trench
(the 75th percentile by default), and joined with the trench's position, mask QC, tracking and decode. The window is
`all`, or `pre` and `post` when `timing.split_frame` is set. The outputs:

* `tables/trenches.parquet`: one row per segmented trench. Use `keep` (mask QC) and `decoded` to select rows.
* `tables/timeseries/fov_<n>.parquet`: one row per trench per frame.
* `tables/tables.json`: the settings the tables were built with.

**What to look for.** The funnel shows how many trenches remain after each stage; a large loss at one step points at
the stage to revisit. `nb.loss_reasons` breaks the losses down. `nb.coverage_plot` shows how many trenches each label
has, which is what limits any comparison between labels.
""")
run_cells("tables")
code("nb.view(nb.tables_summary, KEY, trench=False)")
code("nb.view(nb.funnel, KEY, trench=False)")
code("r = nb.view(nb.loss_reasons, KEY, trench=False)\nfor k, v in (r or {}).items():\n    print(k); display(v)")
code("nb.view(nb.feature_distributions, KEY, trench=False)")
code("nb.view(nb.coverage_plot, KEY, trench=False)")
code("nb.view(nb.stage5_trench, KEY, FOV, TRENCH)")
md("**Reading the tables** in your own analysis:")
code(r"""
import glob
T = pd.read_parquet(f"{RUN.cfg.tables_dir}/trenches.parquet")
good = T[T.keep & T.decoded] if "decoded" in T else T[T.keep]
print(len(T), "trenches,", len(good), "selected")
S = pd.read_parquet(sorted(glob.glob(f"{RUN.cfg.tables_dir}/timeseries/fov_*.parquet"))[0])
good.head()
""")

# ============================================================================ after
md(r"""
## Follow one trench through every stage

Set `FOV` and `TRENCH` (or leave them `None` for a kept trench) and run the cell: crop, masks, features, tracking,
barcode and its row in the table.
""")
code(r"""
for v in (nb.stage1_trench, nb.stage2_trench, nb.stage3_trench, nb.stage3b_trench, nb.stage4_trench, nb.stage5_trench):
    nb.view(v, KEY, FOV, TRENCH)
""")
md(r"""
## Optional: illumination correction of the measured channel

Brightness usually runs a smooth dome across the field that is optical. After a complete run, fit it on the per
trench table and measure again:

```bash
python -m trenchable.flatfield --trenches <output_dir>/tables/trenches.parquet --out <output_dir>/gain.npy
```

It prints the spread of brightness across the field before and after, on fields it was not fitted on. Then set
`features: {pheno-gain: <output_dir>/gain.npy}` in the config and run `features` with `force=True`, then `tables`.
""")
code(r"""
# RUN.run("features", force=True)
# RUN.run("tables")
""")

nb_ = nbf.v4.new_notebook()
nb_["cells"] = cells
nb_.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
out = os.path.join(HERE, "run_pipeline.ipynb")
nbf.write(nb_, out)
print("wrote", out, len(cells), "cells")

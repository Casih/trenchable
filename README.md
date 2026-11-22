# trenchable

A mother machine movie goes in, tables of per trench measurements come out. If the chip was also
imaged by sequential FISH, each trench is matched to its barcode and the tables carry the identity
of what grew there.

The pipeline cuts every trench out of the movie, segments the cells with Cellpose, measures 38
shape and intensity features per cell per frame, tracks the cells to get growth and division, and
reduces all of it to one row per trench and one row per trench per frame. It stops there: what to
test, and how, is left to the analysis.

It is run one stage at a time, from a notebook or from a terminal, and every stage comes with
checks to look at before moving on.

It descends from [TrenchRipper](https://github.com/paulssonlab/TrenchRipper) (Daniel Eaton,
Paulsson lab), which it does not import. The crop file layout and the MARLIN barcode bit order
follow TrenchRipper; the code is a separate implementation. If you use the trench extraction or the
FISH conventions, please cite the MARLIN paper, where TrenchRipper is described: Eaton et al.,
"Essentialome-wide multigenerational imaging reveals mechanistic origins of cell growth laws",
bioRxiv 2025, [doi:10.1101/2025.06.10.658525](https://doi.org/10.1101/2025.06.10.658525).

## What you need

* A time lapse with one fluorescent channel that fills the cells (the default name is `mCherry`),
  as a Nikon `.nd2` file or as an HDF5 file (layout under "Input formats"). Trenches run vertically
  in the image, in horizontal rows. Further channels in the same movie can be measured inside the
  same cell outlines (`extra_channels`).
* A GPU for segmentation. Every other stage runs on CPUs.
* Optional, for decoding: a folder of FISH images and a codebook table.

## Install

```bash
git clone https://github.com/Casih/trenchable.git && cd trenchable
conda env create -f environment.yml      # creates the environment "trenchable" and installs the package
conda activate trenchable
```

or, into an environment you already have: `pip install -e ".[notebook]"`.

`environment.yml` pins the versions the pipeline was checked with (Python 3.10, Cellpose 3.1,
PyTorch 2.6). Cellpose 4 changed its models and is not supported. If PyTorch does not see your GPU,
install the PyTorch build for your CUDA version first, then the rest.

## Quick start with the notebook

`notebooks/run_pipeline.ipynb` is the run sheet. It goes through the stages in order, and for each
one explains what it does, prints the command, runs it, and shows that stage's checks with what to
look for.

```bash
jupyter lab notebooks/run_pipeline.ipynb
```

In its first code cell set `CONFIG` to your config file, then go down the notebook. To run your own
movie, copy `config.example.yaml`, set `movie` and `output_dir` (and `fish_dir` and `codebook` if
you have them), and point `CONFIG` at the copy.

## The same thing from a terminal

Every notebook step is one command. The full sequence, with what to look at after each:

```bash
C=config.yaml

# 1. extract: find the rows of trenches and cut every trench out of the movie
trenchable run $C --only extract --pilot --fovs first:5   # rows and previews only, nothing cut (1 min)
#    look at the rows (notebook section 1b), adjust `extract` in the config if rows are missed
trenchable run $C --only extract                          # the full extraction

# 2. align (FISH only): check the movie to FISH registration of every field, and correct it
trenchable run $C --only align

# 3. qc: score every crop, list the usable trenches
trenchable run $C --only qc                               # look at kymograph/extraction_qc_distributions.png

# 4. segment (GPU): Cellpose masks for every frame of every usable trench
trenchable run $C --only segment

# 5. mask_qc: focus and mask quality per trench, and which end of each crop is the closed end
trenchable run $C --only mask_qc                          # look at masks/qc_audit_v3/scorecard_v2.png and flagged/

# 6. features: 38 features per cell per frame (the slowest stage)
trenchable run $C --only features

# 7. lineage: fit the tracker to this chip, then track cells for growth and division
trenchable run $C --only lineage_calibrate lineage

# 8. FISH (FISH only): signal of every trench in every FISH image, then the barcode bits
trenchable run $C --only fish_signals fish_bits

# 9. decode (codebook only): match each barcode to the codebook
trenchable run $C --only decode

# 10. tables: one row per trench, one row per trench per frame
trenchable run $C --only tables
```

or all of it at once, `trenchable run config.yaml`. Other useful forms:

```bash
trenchable status config.yaml                  # what is on disk for each stage
trenchable run config.yaml --from mask_qc --to tables
trenchable run config.yaml --dry-run           # print the script commands, run nothing
trenchable stages                              # list the stages
```

Every stage prints the script command it runs, and skips work that is already on disk; `--force`
does it again. A terminal run can be checked afterwards by opening the notebook on the same config:
its run cells then find everything done and only the checks do any work.

## The stages and their checks

| stage | what it does | writes (under `output_dir`) | check in the notebook |
|---|---|---|---|
| `extract` | finds the trench rows and trenches of each field, corrects drift, crops each trench through time | `kymograph/kymograph_<fov>.hdf5`, `metadata.parquet`, `lanes/` | rows found against rows expected per field, contact sheet of crop windows, flags for misplaced windows, per field corrections |
| `align` | FISH only: checks the movie to FISH registration of each field and corrects it | `kymograph/fish_alignment.parquet` | shift per field and its trend, overlay of movie and FISH |
| `qc` | scores each crop (occupied, one column of cells, not split) and lists the usable trenches; with FISH also requires FISH signal | `kymograph/extraction_qc.parquet`, `include.parquet` | trenches failing each criterion, score distributions, map of a field coloured by fate, single trench view |
| `segment` | Cellpose masks for every frame of every usable trench | `masks/masks_<fov>.h5` | (checked by `mask_qc`) |
| `mask_qc` | focus and mask quality verdict per trench, and which end of the crop is the closed end | `masks/qc_audit_v3/qc_per_trench_v2.parquet`, scorecard, galleries | verdict mix, focus score against its cutoff, out of focus share per field, galleries of flagged trenches, masks over one trench |
| `features` | 38 features per cell per frame, cells ordered from the closed end | `features/features_<fov>.h5` | file and shape check, feature traces of one trench |
| `lineage_calibrate`, `lineage` | tracks cells between frames; growth rate, division rate and tracking quality per trench | `lineage/trench_<fov>.parquet`, `lineage_<fov>.h5` | tracking status, growth rate and doubling time, tracking error rates, one trench drawn with its tracked cells |
| `fish_signals` | FISH only: brightest pixel of each trench in every FISH image | `fish_signals/linked_fov<n>.parquet` | |
| `fish_bits` | FISH only: flat fields the signals (skipped on runs of fewer than about 18,000 trenches) and calls each bit against nearby trenches | `fish_bits/linked_fov<n>.parquet` | how often each bit is called on against the codebook, signals and bits of one trench |
| `decode` | codebook only: nearest codeword within two bits, with a uniqueness check | `decode/decode.parquet` | trenches per gate, candidates of one trench |
| `tables` | the per trench and per frame tables | `tables/` | columns by group, trenches remaining after each stage, reasons for loss, trenches per label |

Stages marked FISH only or codebook only are skipped when `fish_dir` or `codebook.path` is not
set, and the tables are then built without identity columns.

The checks live in `trenchable.nb` (tables and pictures per stage) and `trenchable.lanes` (the
review of the trench rows), and can be called from any notebook or script:

```python
from trenchable import nb, lanes
RUN = nb.Run("config.yaml")
nb.funnel(RUN.key)                       # trenches remaining after each stage
nb.pick(RUN.key, "focus")                # a few trenches that were dropped as out of focus
nb.stage2_trench(RUN.key, 3, 120)        # masks of field 3, trench 120
```

### Decoding a small run

The FISH illumination correction in `fish_bits` is fitted from the run itself, so it needs many
trenches, which in practice means many fields of view. Each bit is on in roughly half the trenches, so the median signal of a region of
the frame sits between a dim and a bright population. With one field that median follows whichever
barcodes happen to sit there (a, left) and not the lighting, which only shows once hundreds of
fields are pooled (a, right). Dividing by the one field map costs about a third to a half of the
decoded trenches (b).

![Fitted illumination factors from one field and from a whole chip, and decoded trenches against the number of fields used to fit the correction](docs/figures/flatfield_fields.png)

*a, the correction fitted for one FISH image (Cy5, round 1) on one field and on a whole chip of 536
fields. b, trenches decoded in 20 held out fields when the correction is fitted on other fields of
the same chip, relative to calling bits without it; pale points are single draws, lines the
median. Two chips of 536 and 585 fields.*

For that reason the correction is skipped when the run has fewer than
`fish.flatfield_min_per_block` usable trenches per block (2,000 by default, about 18,000 in the
run, 10 to 20 fields on these chips), and the log says so. A small run is still decoded, without
the 1% to 4% more trenches the correction gives a whole chip. `docs/figures/flatfield_fields.py`
repeats the measurement on your own signals.

## Input formats

**Movie.** A Nikon `.nd2`, or an HDF5 file with one dataset per field of view and channel,
`/<fov>/<channel>`, each of shape (frames, height, width), with the fields named `0`, `1`, `2`, ...
Movies from other microscopes can be converted to this layout with a few lines of h5py.

**FISH images.** One HDF5 file per field, channel and round in one folder, named
`fov=<n>_config=<channel>_t=<round>.hdf5` with the image in dataset `data`. `<n>` is the same field
number as in the movie and rounds count from 1. A brightfield image per round (`config=BF`) is
used for registration when present.

**Codebook.** A tab or comma separated table with one column of barcodes (text of 0 and 1, one
character per FISH image) and one column naming what each barcode identifies. `codebook.bit_order`
says how barcode positions map to images: `marlin` (the MARLIN convention), `imaging` (channel by
channel, round by round), or an explicit list.

**A small copy of an experiment.** To try settings quickly or to share data, write chosen fields of
a movie, with their FISH images, to a folder:

```bash
python -m trenchable.movie --movie Experiment.nd2 --fovs 101,102,103,104,105 --channels mCherry \
       --fish-dir FISH --out-dir small_copy
```

## The tables

`tables/trenches.parquet` has one row per segmented trench.

| columns | meaning |
|---|---|
| `file_idx`, `file_trench_idx` | the trench's key in every file of the run: field of view, and index within it |
| `fov`, `row_yc`, `x_centre_fov`, `grid_idx`, `mother_side` | where the trench sits on the camera frame |
| `verdict`, `focus_score`, `closed_end`, `keep` | mask QC. `keep` is false for trenches that were out of focus, cropped, or whose closed end could not be decided |
| `<window>_<feature>` | each feature pooled over all cells and frames of the window, at the 75th percentile by default |
| `occ_<window>`, `ncells_<window>` | fraction of frames with a cell at the closed end; mean cells per frame |
| `<window>_lin_*`, `lin_*` | from tracking: growth rate of the cell at the closed end and of the whole trench (per hour, by length and by volume), division rate, and tracking quality. `lin_status` is `ok` when the trench could be tracked |
| `observed_barcode`, `hamming`, `unique`, `gate`, `decoded`, `label`, ... | the decode, when a codebook was given |

The window is `all` (the whole movie) unless `timing.split_frame` is set, in which case there are
two, `pre` and `post`. The difference between windows is not stored.

`tables/timeseries/fov_<n>.parquet` has one row per trench per frame: the number of cells, each
feature as the median over the trench's cells, and length, area and brightness of the cell at the
closed end. `tables/tables.json` records the settings the tables were built with.

With `extra_channels: [GFP]` in the configuration, each extra channel adds three per cell
measurements, `GFP_mean_intensity`, `GFP_max_intensity` and `GFP_std_intensity`, taken inside the
outlines found on the main channel after subtracting the local background. They appear in every
table like any other feature (`pre_GFP_mean_intensity`, and `GFP_mean_intensity` per frame). Trench
finding, segmentation, mask QC and tracking use the main channel only, and the optional
illumination correction is not applied to extra channels. A channel can be added to a finished
run: `extract` and `features` redo themselves and the masks are kept.

The per cell values behind both are in `features/features_<fov>.h5`: dataset `X` with shape
(trench, position from the closed end, frame, feature), feature names in `X.attrs["features"]`.

### Reading the decode

A barcode is accepted (`decoded`) when it matches a codeword exactly (`gate` H0) or at one bit with
no other label one bit away (H1). A one bit match with two candidate labels is kept as `H1_tied`
and not accepted. Two bit matches that are unique (`H2u`) are reported and can be accepted with
`decode.allow_unique_hamming2: true`; expect them to be much less reliable than H1. When FISH is
configured, trenches with no FISH signal are never segmented, so every row of the table had a
barcode attempt.

## Larger runs

On a cluster, run the heavy stages as job arrays; each task takes its share of the fields.

```bash
trenchable run config.yaml --to qc
sbatch --array=0-7  --export=ALL,CONFIG=$PWD/config.yaml,NSHARDS=8 examples/slurm/segment_array.sbatch
trenchable run config.yaml --only mask_qc
sbatch --array=0-19 --export=ALL,CONFIG=$PWD/config.yaml,STAGE=features,NSHARDS=20 examples/slurm/cpu_array.sbatch
trenchable run config.yaml --only lineage_calibrate
sbatch --array=0-19 --export=ALL,CONFIG=$PWD/config.yaml,STAGE=lineage,NSHARDS=20 examples/slurm/cpu_array.sbatch
trenchable run config.yaml --from fish_signals
```

On one machine with several GPUs, start one `--only segment --shard i --n-shards n` per GPU with
`CUDA_VISIBLE_DEVICES=i`.

## Optional: illumination correction of the measured channel

Brightness usually runs a smooth dome across the field that is optical. After a first complete
run, fit it and measure again:

```bash
python -m trenchable.flatfield --trenches out/tables/trenches.parquet --out out/gain.npy
# set features: {pheno-gain: out/gain.npy} in the config, then
trenchable run config.yaml --only features --force
trenchable run config.yaml --only tables
```

The fit prints the spread of brightness across the field before and after, on fields it was not
fitted on. Fit it on a window in which brightness should not depend on what a trench carries. On a
pilot of a few fields, add `--min-per-bin 5`.

## Settings

`config.example.yaml` shows the common ones and `src/trenchable/config.py` lists all of them with
their defaults. The sections `extract`, `segment`, `mask_qc` and `features` are passed to the
stage's script as command line options, so anything a script accepts can be set there;
`python -m trenchable.<script> --help` lists the options. The defaults are the values the pipeline
was developed with: 13 px trenches on a 15 px pitch at 10 minutes per frame, Cellpose
`bact_fluor_cp3` at diameter 24, FISH in three colours and ten rounds on a 2304 by 4096 camera.
Two of them are tied to that setup and worth checking on another one: `mask_qc.focus-cutoff`, and
the frame size in `fish`.

## Tests

```bash
pip install pytest && pytest
```

## License

MIT, see `LICENSE`.

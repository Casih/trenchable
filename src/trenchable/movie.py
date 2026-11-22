"""Reading the time lapse.

Two formats are read. A Nikon `.nd2` file is read with nd2reader. An HDF5 file (`.h5`, `.hdf5`)
is the plain alternative for movies from other microscopes, and the format of the example data:

    /<fov>/<channel>     uint16, shape (T, H, W): one dataset per field of view and channel
    attrs["channels"]    the channel names (optional; read from the first field when absent)

with the fields named 0, 1, 2, ... `python -m trenchable.movie` writes such a file from chosen
fields of an `.nd2`, with the matching FISH images, as a small copy of an experiment to try the
pipeline on or to share.
"""
from __future__ import annotations

import argparse
import os
import shutil

import numpy as np


def _is_h5(path):
    return str(path).lower().endswith((".h5", ".hdf5"))


def info(path):
    """dict(n_fov, T, H, W, channels) of a movie."""
    if _is_h5(path):
        import h5py
        with h5py.File(path, "r") as h:
            fovs = sorted(int(k) for k in h.keys() if k.isdigit())
            if fovs != list(range(len(fovs))):
                raise ValueError(f"{path}: fields must be named 0..n-1, found {fovs[:5]}...")
            g = h[str(fovs[0])]
            chans = [c.decode() if isinstance(c, bytes) else str(c) for c in h.attrs["channels"]] \
                if "channels" in h.attrs else sorted(g.keys())
            T, H, W = g[chans[0]].shape
        return dict(n_fov=len(fovs), T=T, H=H, W=W, channels=chans)
    from nd2reader import ND2Reader
    with ND2Reader(path) as f:
        return dict(n_fov=f.sizes["v"], T=f.sizes["t"], H=f.sizes["y"], W=f.sizes["x"],
                    channels=list(f.metadata["channels"]))


def load_fov_stack(path, fov, channel):
    """(T, H, W) uint16 of one field of view and channel."""
    if _is_h5(path):
        import h5py
        with h5py.File(path, "r") as h:
            g = h[str(int(fov))]
            if channel not in g:
                raise ValueError(f"requested channel {channel!r} not in {sorted(g.keys())}")
            return g[channel][:].astype(np.uint16, copy=False)
    from nd2reader import ND2Reader
    with ND2Reader(path) as f:
        f.default_coords["v"] = fov
        f.bundle_axes = "yx"
        f.iter_axes = "t"
        chans = f.metadata["channels"]
        # A single channel nd2 exposes no 'c' axis; setting default_coords['c'] then raises. The
        # frame data is already the sole channel, so only pin 'c' when there are several.
        if len(chans) > 1:
            f.default_coords["c"] = chans.index(channel)
        elif channel not in chans:
            raise ValueError(f"requested channel {channel!r} not in {chans}")
        T = f.sizes["t"]
        H, W = f.sizes["y"], f.sizes["x"]
        out = np.empty((T, H, W), dtype=np.uint16)
        for t in range(T):
            out[t] = np.asarray(f[t])
    return out


FISH_CONFIGS = ("BF", "GFP", "Cy5", "Cy7", "RFP")


def subset(movie, fovs, out_dir, channels=None, fish_dir=None, fish_rounds=10, compression=4):
    """Write fields `fovs` of `movie` to <out_dir>/movie.h5 as fields 0..n-1, and copy their FISH
    images to <out_dir>/FISH/ under the new numbers. Returns the paths written."""
    import h5py
    os.makedirs(out_dir, exist_ok=True)
    meta = info(movie)
    channels = list(channels or meta["channels"])
    out = os.path.join(out_dir, "movie.h5")
    with h5py.File(out, "w") as h:
        h.attrs["channels"] = channels
        h.attrs["source_fovs"] = [int(f) for f in fovs]
        for new, fov in enumerate(fovs):
            for ch in channels:
                st = load_fov_stack(movie, fov, ch)
                h.create_dataset(f"{new}/{ch}", data=st, chunks=(1, min(256, st.shape[1]), min(256, st.shape[2])), compression="gzip",
                                 compression_opts=compression, shuffle=True)
                print(f"[movie] field {fov} -> {new}  {ch}  {st.shape}", flush=True)
    n_fish = 0
    if fish_dir:
        fd = os.path.join(out_dir, "FISH")
        os.makedirs(fd, exist_ok=True)
        for new, fov in enumerate(fovs):
            for cfg in FISH_CONFIGS:
                for t in range(1, fish_rounds + 1):
                    src = os.path.join(fish_dir, f"fov={fov}_config={cfg}_t={t}.hdf5")
                    if os.path.exists(src):
                        shutil.copyfile(src, os.path.join(fd, f"fov={new}_config={cfg}_t={t}.hdf5"))
                        n_fish += 1
        print(f"[movie] copied {n_fish} FISH images", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Write chosen fields of a movie (and their FISH images) as a small copy.")
    ap.add_argument("--movie", required=True)
    ap.add_argument("--fovs", required=True, help="comma separated fields of view to keep")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--channels", default=None, help="comma separated channels to keep (default all)")
    ap.add_argument("--fish-dir", default=None)
    ap.add_argument("--fish-rounds", type=int, default=10)
    a = ap.parse_args()
    subset(a.movie, [int(x) for x in a.fovs.split(",")], a.out_dir,
           a.channels.split(",") if a.channels else None, a.fish_dir, a.fish_rounds)


if __name__ == "__main__":
    main()

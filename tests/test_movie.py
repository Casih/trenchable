import h5py
import numpy as np
import pytest

from trenchable import movie


def _write(path, n_fov=2, T=3, H=8, W=10):
    rng = np.random.default_rng(0)
    data = rng.integers(0, 4000, (n_fov, T, H, W), dtype=np.uint16)
    with h5py.File(path, "w") as h:
        h.attrs["channels"] = ["mCherry"]
        for v in range(n_fov):
            h.create_dataset(f"{v}/mCherry", data=data[v])
    return data


def test_hdf5_movie_round_trip(tmp_path):
    p = str(tmp_path / "movie.h5")
    data = _write(p)
    assert movie.info(p) == dict(n_fov=2, T=3, H=8, W=10, channels=["mCherry"])
    st = movie.load_fov_stack(p, 1, "mCherry")
    assert st.dtype == np.uint16 and np.array_equal(st, data[1])
    with pytest.raises(ValueError):
        movie.load_fov_stack(p, 0, "GFP")


def test_subset_renumbers_fields(tmp_path):
    p = str(tmp_path / "movie.h5")
    data = _write(p, n_fov=3)
    out = movie.subset(p, [2, 0], str(tmp_path / "small"))
    assert movie.info(out)["n_fov"] == 2
    assert np.array_equal(movie.load_fov_stack(out, 0, "mCherry"), data[2])
    assert np.array_equal(movie.load_fov_stack(out, 1, "mCherry"), data[0])

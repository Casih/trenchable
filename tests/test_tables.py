import h5py
import numpy as np
import pandas as pd

from trenchtable import tables as T

NAMES = ["axis_major_length", "area", "mean_intensity", "convexity"]


def _features(path, X, ti):
    with h5py.File(path, "w") as h:
        d = h.create_dataset("X", data=X)
        d.attrs["features"] = NAMES
        h.create_dataset("trench_idx", data=ti)


def test_windows_percentiles_and_joins(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(1, 2, size=(3, 4, 10, 4)).astype(np.float32)
    X[1, 2:, :, :] = np.nan                       # trench 1 holds two cells
    X[2, 0, 5:, :] = np.nan                       # trench 2 loses its closed end cell at frame 5
    feat = tmp_path / "features"; feat.mkdir()
    _features(feat / "features_7.h5", X, np.array([0, 1, 2]))
    qc = tmp_path / "qc.parquet"
    pd.DataFrame(dict(file_idx=7, file_trench_idx=[0, 1, 2], verdict=["clean", "drop_outoffocus", "flag_dip"],
                      focus_score=[.1, .01, .1], closed_end=["low"] * 3)).to_parquet(qc)
    out = T.build(str(feat), str(tmp_path / "t"), qc_parquet=str(qc), split_frame=4,
                  percentile=75, percentile_by_feature={"convexity": 25}, workers=1)
    d = pd.read_parquet(out)
    assert len(d) == 3 and d.keep.tolist() == [True, False, True]
    np.testing.assert_allclose(d.pre_area[0], np.nanpercentile(X[0, :, :4, 1], 75), rtol=1e-6)
    np.testing.assert_allclose(d.post_convexity[0], np.nanpercentile(X[0, :, 4:, 3], 25), rtol=1e-6)
    assert d.ncells_pre[1] == 2 and d.occ_post[2] == np.float64(1 / 6)
    ts = pd.read_parquet(tmp_path / "t" / "timeseries" / "fov_7.parquet")
    assert len(ts) == 30 and ts.n_cells[ts.file_trench_idx == 1].eq(2).all()

    one = pd.read_parquet(T.build(str(feat), str(tmp_path / "u"), workers=1, timeseries=False))
    assert "all_area" in one.columns and "pre_area" not in one.columns

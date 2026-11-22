"""Extra channels are measured inside the masks of the main channel."""
import numpy as np

from trenchable import features_from_masks as F


def _trench(T=3, H=60, W=13):
    rng = np.random.default_rng(0)
    masks = np.zeros((T, H, W), np.uint16)
    masks[:, 5:20, 3:10] = 1
    masks[:, 25:45, 3:10] = 2
    main = rng.integers(100, 110, (T, H, W)).astype(np.uint16)
    main[masks == 1] += 1000
    main[masks == 2] += 3000
    return main, masks


def test_names_and_shape():
    main, masks = _trench()
    X, _ = F.features_from_trench(main, masks, "low", 8, 1.0, {"GFP": main})
    names = F.feature_names(["GFP"])
    assert names[:len(F.FEATURE_NAMES)] == list(F.FEATURE_NAMES)
    assert names[-3:] == ["GFP_mean_intensity", "GFP_max_intensity", "GFP_std_intensity"]
    assert X.shape == (8, 3, len(names))


def test_main_features_unchanged_and_extra_follows_the_cell():
    main, masks = _trench()
    gfp = (main // 2 + 200).astype(np.uint16)
    X0, _ = F.features_from_trench(main, masks, "low", 8)
    X1, _ = F.features_from_trench(main, masks, "low", 8, 1.0, {"GFP": gfp})
    n = len(F.FEATURE_NAMES)
    np.testing.assert_array_equal(X0, X1[:, :, :n])
    i = F.FEATURE_NAMES.index("mean_intensity")
    ratio = X1[:2, :, n] / X1[:2, :, i]             # two cells, every frame
    np.testing.assert_allclose(ratio, 0.5, atol=0.01)
    assert np.isnan(X1[2:, :, n]).all()


def test_closed_end_high_keeps_cell_and_value_together():
    main, masks = _trench()
    gfp = (main // 2 + 200).astype(np.uint16)
    X, _ = F.features_from_trench(main, masks, "high", 8, 1.0, {"GFP": gfp})
    n = len(F.FEATURE_NAMES); i = F.FEATURE_NAMES.index("mean_intensity")
    assert X[0, 0, i] > X[1, 0, i]                  # the bright cell is now nearest the closed end
    np.testing.assert_allclose(X[:2, :, n] / X[:2, :, i], 0.5, atol=0.01)

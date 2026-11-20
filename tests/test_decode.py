import numpy as np
import pandas as pd

from trenchtable import decode as D


def test_marlin_order_matches_reference():
    ref = [0, 1, 6, 7, 12, 13, 18, 19, 24, 25, 2, 3, 8, 9, 14, 15, 20, 21, 26, 27,
           4, 5, 10, 11, 16, 17, 22, 23, 28, 29]
    assert D.marlin_order(3, 10).tolist() == ref


def _flip(s, *pos):
    b = list(s)
    for p in pos:
        b[p] = "1" if b[p] == "0" else "0"
    return "".join(b)


def test_decode_gates(tmp_path):
    n = 12
    a, b, c = "110000000000", "000000001111", "010000000000"       # c is one bit from a
    pd.DataFrame(dict(barcode=[a, b, c], variant=["A", "B", "C"], note=["x", "y", "z"])
                 ).to_csv(tmp_path / "cb.tsv", sep="\t", index=False)
    obs = [a,                         # exact, one bit from C
           _flip(b, 0),               # one bit from B only
           "100000000000",            # absent; one bit from a ("110000000000") and nothing else -> H1
           _flip(b, 0, 1),            # two bits from B only
           "111111111111"]            # far from everything
    bits = tmp_path / "bits"; bits.mkdir()
    pd.DataFrame(dict(file_idx=0, file_trench_idx=range(len(obs)), observed_barcode=obs)
                 ).to_parquet(bits / "linked_fov0.parquet")
    d = D.run(str(bits), str(tmp_path / "cb.tsv"), str(tmp_path / "out.parquet"), label_col="variant",
              keep=["note"], bit_order="imaging", n_channels=3, n_rounds=4)
    assert d.gate.tolist() == ["H0", "H1", "H1", "H2u", "none"]
    assert d.label.tolist()[:4] == ["A", "B", "A", "B"]
    assert d.near_other_label.tolist()[0] is True or bool(d.near_other_label.iloc[0])
    assert d.decoded.tolist() == [True, True, True, False, False]
    assert d.hamming.tolist() == [0, 1, 1, 2, -1]
    assert d.note.tolist()[:2] == ["x", "y"]


def test_one_bit_tie_is_not_decoded(tmp_path):
    pd.DataFrame(dict(barcode=["1100", "0000"], variant=["A", "B"])).to_csv(tmp_path / "cb.tsv", sep="\t", index=False)
    bits = tmp_path / "bits"; bits.mkdir()
    pd.DataFrame(dict(file_idx=[0], file_trench_idx=[0], observed_barcode=["0100"])).to_parquet(bits / "linked_fov0.parquet")
    d = D.run(str(bits), str(tmp_path / "cb.tsv"), str(tmp_path / "o.parquet"), label_col="variant",
              bit_order="imaging", n_channels=2, n_rounds=2)
    assert d.gate.iloc[0] == "H1_tied" and not d.decoded.iloc[0]

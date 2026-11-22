#!/usr/bin/env python
"""Decode: look up every trench's observed FISH barcode in a codebook.

IN : <bits>/linked_fov*.parquet (observed_barcode, one 0/1 character per imaged bit) and a codebook
     table with a barcode column and a label column (what a barcode identifies).
OUT: one parquet, one row per trench with a called barcode:
       hamming            distance to the nearest codeword: 0, 1, 2, or -1 when none is within 2
       unique             every codeword at that distance carries the same label
       near_other_label   an exact match that sits one bit from a codeword with a different label
                          (a flag, not a filter)
       gate               H0 exact, H1 one bit and unique, H1_tied one bit and ambiguous,
                          H2u two bits and unique, none otherwise
       decoded            the call is accepted under --max-hamming / --allow-unique-hamming2
       label, codebook_barcode and any --keep columns of the assigned codeword

Barcodes are compared in imaging order: bit i of the observed barcode is (channel, round) i,
channels in the configured order and rounds ascending inside each channel. `bit_order` says which
codebook bit that image reads. All codewords within distance 2 are found by probing an exact
dictionary with the one bit and two bit neighbours of the observation, which is exact for the
distance <= 2 decision without scanning the codebook.

A one bit tie is assigned to the first tied codeword in imaging order. That is probe order, not
evidence, so ties are labelled H1_tied and are never `decoded`.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import os

import numpy as np
import pandas as pd


def marlin_order(n_channels: int, n_rounds: int) -> np.ndarray:
    """Codebook bit read by each imaged bit under the MARLIN convention: the codebook cycles through
    the channels two rounds at a time. For 3 channels and 10 rounds this is
    [0,1,6,7,...,24,25, 2,3,8,9,...,26,27, 4,5,10,11,...,28,29]."""
    return np.array([(r // 2) * (2 * n_channels) + 2 * c + (r % 2)
                     for c in range(n_channels) for r in range(n_rounds)], dtype=np.int64)


def resolve_order(bit_order, n_channels, n_rounds) -> np.ndarray:
    n = n_channels * n_rounds
    if isinstance(bit_order, str) and bit_order == "marlin":
        if n_rounds % 2:
            raise ValueError("the marlin bit order needs an even number of rounds")
        o = marlin_order(n_channels, n_rounds)
    elif isinstance(bit_order, str) and bit_order == "imaging":
        o = np.arange(n)
    else:
        o = np.array([int(x) for x in (bit_order.split(",") if isinstance(bit_order, str) else bit_order)])
    if sorted(o.tolist()) != list(range(n)):
        raise ValueError(f"bit_order must be a permutation of 0..{n - 1}")
    return o


def _weights(n):
    return np.uint64(1) << np.arange(n, dtype=np.uint64)


def pack(barcodes, n) -> np.ndarray:
    """0/1 strings -> packed uint64."""
    return (np.array([[int(c) for c in s] for s in barcodes], dtype=np.uint8).astype(np.uint64) * _weights(n)).sum(axis=1)


def load_codebook(path, barcode_col, label_col, keep, order):
    n = len(order)
    if n > 63:
        raise ValueError("barcodes longer than 63 bits are not supported")
    sep = "," if path.lower().endswith(".csv") else "\t"
    want = {barcode_col, label_col, *keep}
    cb = pd.read_csv(path, sep=sep, low_memory=False, usecols=lambda c: c in want,
                     dtype={barcode_col: str})      # as text: a barcode may start with 0
    missing = want - set(cb.columns)
    if missing:
        raise KeyError(f"{path}: missing column(s) {sorted(missing)}")
    cb = cb[cb[barcode_col].notna()].copy()
    cb[barcode_col] = cb[barcode_col].astype(str)
    cb = cb[cb[barcode_col].str.len() == n].reset_index(drop=True)
    if not len(cb):
        raise ValueError(f"{path}: no barcode of {n} bits in column {barcode_col!r}")
    bits = np.array([[int(c) for c in b] for b in cb[barcode_col]], dtype=np.uint8)[:, order]
    ints = (bits.astype(np.uint64) * _weights(n)).sum(axis=1)
    exact = {}
    for i, v in enumerate(ints.tolist()):
        exact.setdefault(v, i)
    return cb, exact


def decode(arr, exact, lab, n):
    """Nearest codeword within distance 2, with label level uniqueness.
    Returns (hamming, row, unique, near_other_label) per observation; hamming is -1 for no match."""
    one = [int(np.uint64(1) << np.uint64(b)) for b in range(n)]
    two = [one[i] ^ one[j] for i, j in itertools.combinations(range(n), 2)]
    uq, inv = np.unique(arr, return_inverse=True)
    m = len(uq)
    ham = np.full(m, -1, np.int16); idx = np.full(m, -1, np.int64)
    uniq = np.zeros(m, bool); near = np.zeros(m, bool)
    for k, v in enumerate(uq.tolist()):
        j = exact.get(v)
        if j is not None:
            ham[k] = 0; idx[k] = j; uniq[k] = True
            near[k] = any(lab[exact[v ^ b]] != lab[j] for b in one if (v ^ b) in exact)
            continue
        hits = [exact[v ^ b] for b in one if (v ^ b) in exact]
        if hits:
            ham[k] = 1; idx[k] = hits[0]; uniq[k] = len({lab[h] for h in hits}) == 1
            continue
        hits = [exact[v ^ b] for b in two if (v ^ b) in exact]
        if hits:
            ham[k] = 2; idx[k] = hits[0]; uniq[k] = len({lab[h] for h in hits}) == 1
    return ham[inv], idx[inv], uniq[inv], near[inv]


def run(bits_dir, codebook, out, barcode_col="barcode", label_col=None, keep=(), bit_order="marlin",
        n_channels=3, n_rounds=10, max_hamming=1, allow_h2u=False):
    n = n_channels * n_rounds
    order = resolve_order(bit_order, n_channels, n_rounds)
    keep = [c for c in keep if c not in (barcode_col, label_col)]
    cb, exact = load_codebook(codebook, barcode_col, label_col, keep, order)
    fs = sorted(glob.glob(os.path.join(bits_dir, "linked_fov*.parquet")))
    if not fs:
        raise SystemExit(f"no linked_fov*.parquet in {bits_dir}")
    d = pd.concat([pd.read_parquet(p, columns=["file_idx", "file_trench_idx", "observed_barcode"]) for p in fs],
                  ignore_index=True)
    lab = cb[label_col].to_numpy()
    ham, idx, uq, near = decode(pack(d.observed_barcode.astype(str).tolist(), n), exact, lab, n)
    ok = idx >= 0
    d["hamming"] = ham; d["unique"] = uq; d["near_other_label"] = near
    d["gate"] = np.select([ham == 0, (ham == 1) & uq, (ham == 1) & ~uq, (ham == 2) & uq],
                          ["H0", "H1", "H1_tied", "H2u"], default="none")
    accept = ["H0"] + (["H1"] if max_hamming >= 1 else []) + (["H2u"] if (max_hamming >= 2 or allow_h2u) else [])
    d["decoded"] = d.gate.isin(accept)
    for col, src in [("label", label_col), ("codebook_barcode", barcode_col)] + [(c, c) for c in keep]:
        v = np.full(len(d), None, dtype=object); v[ok] = cb[src].to_numpy()[idx[ok]]; d[col] = v
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    d.to_parquet(out, index=False)
    print(f"[decode] {len(cb):,} codewords, {len(d):,} trenches with a called barcode")
    for g, c in d.gate.value_counts().items():
        print(f"[decode]   {g:8s} {c:>9,}  ({100 * c / len(d):.1f}%)")
    print(f"[decode] decoded (gates {'+'.join(accept)}): {int(d.decoded.sum()):,} trenches, "
          f"{d.loc[d.decoded, 'label'].nunique():,} labels -> {out}")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits-dir", required=True)
    ap.add_argument("--codebook", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--barcode-column", default="barcode")
    ap.add_argument("--label-column", required=True)
    ap.add_argument("--keep", default="", help="comma separated codebook columns to carry")
    ap.add_argument("--bit-order", default="marlin", help="marlin | imaging | comma separated permutation")
    ap.add_argument("--n-channels", type=int, default=3)
    ap.add_argument("--n-rounds", type=int, default=10)
    ap.add_argument("--max-hamming", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--allow-unique-hamming2", action="store_true")
    a = ap.parse_args()
    run(a.bits_dir, a.codebook, a.out, a.barcode_column, a.label_column,
        [c for c in a.keep.split(",") if c], a.bit_order, a.n_channels, a.n_rounds,
        a.max_hamming, a.allow_unique_hamming2)


if __name__ == "__main__":
    main()

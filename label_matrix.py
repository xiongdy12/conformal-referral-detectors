#!/usr/bin/env python
"""Build the KxK soft-label matrix Q (row k = target grade distribution for an annotated grade k).

Two sources, which can be mixed:

1) Empirical, from the inter-rater study (100 double-annotated images, matched surfaces IoU>=0.5):
       python label_matrix.py --confusion interrater_confusion.csv --mix 0.5 -o label_matrix.npy
   interrater_confusion.csv: 7x7 counts, rows = rater A grade, cols = rater B grade (no header).
   The matrix is symmetrised (A vs B is arbitrary), row-normalised, then mixed with the identity:
       Q = mix * I + (1 - mix) * Q_emp

2) Parametric ordinal smoothing (no inter-rater data needed):
       python label_matrix.py --eps 0.1 --eps-pair 1,2:0.3 -o label_matrix.npy
   Each ordinal neighbour (+-1) of grade k receives eps/2 of its mass (interior grades keep 1-eps).
   --eps-pair i,j:e overrides eps for one boundary, e.g. 1,2:0.4 for the ambiguous D1/D2 boundary.
"""

import argparse

import numpy as np


def from_confusion(C: np.ndarray, mix: float) -> np.ndarray:
    C = np.asarray(C, float)
    S = C + C.T
    S = S / np.clip(S.sum(1, keepdims=True), 1e-12, None)
    K = len(S)
    return mix * np.eye(K) + (1 - mix) * S


def parametric(K: int, eps: float, pairs: dict) -> np.ndarray:
    """Neighbour j of grade k receives e_kj / 2 of the mass (e_kj = eps unless overridden by --eps-pair)."""
    Q = np.eye(K)
    for k in range(K):
        for j in (k - 1, k + 1):
            if 0 <= j < K:
                share = pairs.get(tuple(sorted((k, j))), eps) / 2
                Q[k, j] += share
                Q[k, k] -= share
    assert np.all(Q >= 0), "smoothing too large"
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nc", type=int, default=7)
    ap.add_argument("--confusion", default="")
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--eps-pair", action="append", default=[], help="e.g. 1,2:0.3")
    ap.add_argument("-o", "--out", default="label_matrix.npy")
    a = ap.parse_args()

    if a.confusion:
        Q = from_confusion(np.loadtxt(a.confusion, delimiter=","), a.mix)
    else:
        pairs = {}
        for p in a.eps_pair:
            ij, e = p.split(":")
            i, j = map(int, ij.split(","))
            pairs[tuple(sorted((i, j)))] = float(e)
        Q = parametric(a.nc, a.eps, pairs)
    assert Q.shape == (a.nc, a.nc)
    np.save(a.out, Q)
    np.set_printoptions(precision=3, suppress=True)
    print(Q)
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()

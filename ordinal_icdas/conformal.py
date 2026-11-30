"""Split-conformal tools for ordinal grading and referral triage.

All functions are pure numpy and operate on cached model outputs, so thousands of random
calibration/test splits run in seconds.

Lesion-level prediction sets (input: grade distribution d = p / sum(p) for matched lesions)
    lac      : score = 1 - d[y]                                  (Sadinle et al., 2019)
    aps      : score = mass of grades ranked strictly above y    (Romano et al., 2020, non-randomised)
    ordinal  : like aps, but grades are added by growing a contiguous interval from the mode,
               so every set is an interval of ICDAS grades, e.g. {D1, D2}  (Lu et al., 2022)
    lac_cc   : class-conditional (Mondrian) LAC -> coverage guaranteed for every grade separately

Image-level triage
    sensitivity_threshold : largest threshold whose sensitivity on new positives is >= 1 - alpha
    crc_fnr_threshold     : conformal risk control (Angelopoulos et al., 2024) of the expected
                            fraction of referral-grade lesions missed per image
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------------------------------------
# quantile
# ---------------------------------------------------------------------------------------------
def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    if n == 0:
        return np.inf
    level = math.ceil((n + 1) * (1 - alpha)) / n
    if level > 1:
        return np.inf
    return float(np.quantile(scores, level, method="higher"))


# ---------------------------------------------------------------------------------------------
# lesion-level scores and sets
# ---------------------------------------------------------------------------------------------
def _order_aps(d: np.ndarray) -> np.ndarray:
    return np.argsort(-d, axis=1, kind="stable")


def _order_ordinal(d: np.ndarray) -> np.ndarray:
    """Inclusion order obtained by growing a contiguous interval from the mode."""
    n, K = d.shape
    order = np.empty((n, K), dtype=int)
    for i in range(n):
        lo = hi = int(np.argmax(d[i]))
        order[i, 0] = lo
        for t in range(1, K):
            left = d[i, lo - 1] if lo > 0 else -1.0
            right = d[i, hi + 1] if hi < K - 1 else -1.0
            if left >= right:
                lo -= 1
                order[i, t] = lo
            else:
                hi += 1
                order[i, t] = hi
    return order


def _exclusive_mass(d: np.ndarray, order: np.ndarray) -> np.ndarray:
    """m[i, k] = probability mass of grades included strictly before grade k."""
    sorted_d = np.take_along_axis(d, order, 1)
    excl = np.cumsum(sorted_d, 1) - sorted_d
    m = np.empty_like(d)
    np.put_along_axis(m, order, excl, 1)
    return m


def all_scores(d: np.ndarray, method: str) -> np.ndarray:
    """Nonconformity score of every candidate grade, shape (n, K)."""
    if method in ("lac", "lac_cc"):
        return 1.0 - d
    if method == "aps":
        return _exclusive_mass(d, _order_aps(d))
    if method == "ordinal":
        return _exclusive_mass(d, _order_ordinal(d))
    raise ValueError(method)


def calibrate_sets(S_cal: np.ndarray, y_cal: np.ndarray, alpha: float, method: str, K: int):
    """Return the threshold(s): a float, or a length-K array for class-conditional methods."""
    s = S_cal[np.arange(len(y_cal)), y_cal]
    if method == "lac_cc":
        return np.array([conformal_quantile(s[y_cal == k], alpha) for k in range(K)])
    return conformal_quantile(s, alpha)


def predict_sets(S: np.ndarray, qhat) -> np.ndarray:
    """Boolean membership matrix (n, K)."""
    q = np.asarray(qhat)
    return S <= (q[None, :] if q.ndim else q)


def set_metrics(sets: np.ndarray, y: np.ndarray, K: int) -> dict:
    n = len(y)
    cover = sets[np.arange(n), y]
    size = sets.sum(1)
    out = {
        "coverage": float(cover.mean()) if n else np.nan,
        "size": float(size.mean()) if n else np.nan,
        "empty": float((size == 0).mean()) if n else np.nan,
        "singleton": float((size == 1).mean()) if n else np.nan,
        "per_class_coverage": [float(cover[y == k].mean()) if (y == k).any() else np.nan for k in range(K)],
        "per_class_size": [float(size[y == k].mean()) if (y == k).any() else np.nan for k in range(K)],
    }
    if K >= 3:  # how often the set is exactly the early-lesion interval {D1, D2}
        early = sets[:, 1] & sets[:, 2] & (size == 2)
        out["set_eq_D1D2"] = float(early.mean()) if n else np.nan
    return out


# ---------------------------------------------------------------------------------------------
# image-level triage
# ---------------------------------------------------------------------------------------------
def sensitivity_threshold(pos_scores: np.ndarray, alpha: float) -> float:
    """lambda such that P(score_new >= lambda | positive) >= 1 - alpha (refer if score >= lambda)."""
    n = len(pos_scores)
    k = math.floor(alpha * (n + 1))
    if k < 1:
        return -np.inf  # not enough positives: refer everyone
    return float(np.sort(pos_scores)[k - 1])


def sens_spec(scores: np.ndarray, labels: np.ndarray, lam: float) -> tuple[float, float]:
    pred = scores >= lam
    pos, neg = labels == 1, labels == 0
    sens = float(pred[pos].mean()) if pos.any() else np.nan
    spec = float((~pred[neg]).mean()) if neg.any() else np.nan
    return sens, spec


def crc_fnr_threshold(lesion_scores: list[np.ndarray], alpha: float) -> float:
    """Conformal risk control of the per-image false-negative rate over target lesions.

    lesion_scores[i] holds, for image i, the score of every ground-truth target lesion (best
    overlapping detection, 0 if none). Loss_i(lam) = fraction of those lesions with score < lam,
    bounded by B = 1. Returns the largest lam with (n * Rhat(lam) + B) / (n + 1) <= alpha.
    """
    lesion_scores = [np.asarray(s) for s in lesion_scores if len(s)]
    n = len(lesion_scores)
    if n == 0:
        return -np.inf
    grid = np.unique(np.concatenate(lesion_scores))[::-1]  # descending candidate thresholds
    best = -np.inf
    for lam in grid:
        risk = np.mean([(s < lam).mean() for s in lesion_scores])
        if (n * risk + 1.0) / (n + 1) <= alpha:
            best = lam
            break  # loss is monotone in lam: first feasible from the top is the largest
    return float(best)


def fnr(lesion_scores: list[np.ndarray], lam: float) -> float:
    ls = [np.asarray(s) for s in lesion_scores if len(s)]
    return float(np.mean([(s < lam).mean() for s in ls])) if ls else np.nan


# ---------------------------------------------------------------------------------------------
# calibration / agreement metrics
# ---------------------------------------------------------------------------------------------
def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def weighted_kappa(y1: np.ndarray, y2: np.ndarray, K: int, weights: str = "quadratic") -> float:
    O = np.zeros((K, K))
    np.add.at(O, (y1, y2), 1)
    if O.sum() == 0:
        return np.nan
    W = np.subtract.outer(np.arange(K), np.arange(K)).astype(float)
    W = W**2 if weights == "quadratic" else np.abs(W) if weights == "linear" else (W != 0).astype(float)
    W /= W.max()
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return float(1 - (W * O).sum() / max((W * E).sum(), 1e-12))

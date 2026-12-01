#!/usr/bin/env python
"""Ordinal-agreement metrics + conformal prediction sets + conformal referral triage.

Step 1 (GPU, once per checkpoint): run the detector on a split and cache everything:
    python evaluate.py --weights runs/ordinal/X/weights/best.pt --data data/icdas.yaml --split test \
        --patient-map patients.csv --out results/X

Step 2 (CPU, seconds): repeated patient-level calibration/test splits on the cache
    (runs automatically after step 1; rerun alone with --from-cache results/X/cache.npz)

patients.csv: two columns `image,patient` (image = file name or stem). Without it every image is
its own group, which is NOT valid when one patient contributes several views; use the same file
you used for the 70/20/10 patient split.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ordinal_icdas.conformal import (  # noqa: E402
    all_scores,
    calibrate_sets,
    crc_fnr_threshold,
    ece,
    fnr,
    predict_sets,
    sens_spec,
    sensitivity_threshold,
    set_metrics,
    weighted_kappa,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


# =============================================================================================
# inference + matching
# =============================================================================================
def list_images(src) -> list[str]:
    srcs = src if isinstance(src, list) else [src]
    files = []
    for s in srcs:
        s = str(s)
        if os.path.isdir(s):
            files += [f for f in glob.glob(os.path.join(s, "**", "*"), recursive=True) if f.lower().endswith(IMG_EXT)]
        elif s.endswith(".txt"):
            base = os.path.dirname(s)
            for ln in open(s):
                ln = ln.strip()
                if ln:
                    files.append(ln if os.path.isabs(ln) else os.path.normpath(os.path.join(base, ln)))
    return sorted(files)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    area = lambda x: np.prod(x[:, 2:] - x[:, :2], 1)  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def greedy_match(iou: np.ndarray, thr: float):
    """One-to-one class-agnostic matching by descending IoU. Returns list of (gt, det)."""
    pairs, used_g, used_d = [], set(), set()
    if iou.size == 0:
        return pairs
    gi, di = np.where(iou >= thr)
    for k in np.argsort(-iou[gi, di]):
        g, d = gi[k], di[k]
        if g not in used_g and d not in used_d:
            pairs.append((g, d))
            used_g.add(g)
            used_d.add(d)
    return pairs


def run_inference(a) -> dict:
    import cv2
    import torch

    import ordinal_icdas  # noqa: F401  (registers classes for unpickling)
    from ordinal_icdas.ordinal import is_ordinal
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.data.utils import check_det_dataset, img2label_paths
    from ultralytics.utils import ops
    from ultralytics.utils.nms import non_max_suppression

    for m in filter(None, a.preimport.split(",")):
        __import__(m)

    device = torch.device(a.device if a.device == "cpu" else f"cuda:{a.device}")
    model = YOLO(a.weights).model.float().eval().to(device)
    ordinal = is_ordinal(model)
    nc = model.model[-1].nc
    data = check_det_dataset(a.data)
    files = list_images(data[a.split])
    labels = img2label_paths(files)
    print(f"[eval] {len(files)} images, nc={nc}, head={'ordinal' if ordinal else 'flat'}")

    lb = LetterBox(new_shape=(a.imgsz, a.imgsz), auto=False, stride=32)
    rec = dict(
        les_img=[], les_gt=[], les_p=[], les_conf=[],  # matched lesions
        miss_img=[], miss_gt=[],  # unmatched GT
        img_name=[], img_maxgt=[], img_score=[], img_fixed=[],  # per image
        tgt_img=[], tgt_grade=[], tgt_score=[],  # every GT lesion with its best overlapping P(>=t)
        n_fp=0,
    )
    thr_grades = (1, 3, 5)
    for i0 in range(0, len(files), a.batch):
        chunk = files[i0 : i0 + a.batch]
        ims = [cv2.imread(f) for f in chunk]
        x = np.stack([lb(image=im)[..., ::-1].transpose(2, 0, 1) for im in ims])
        x = torch.from_numpy(np.ascontiguousarray(x)).to(device).float() / 255.0
        with torch.no_grad():
            y = model(x)
            y = y[0] if isinstance(y, (list, tuple)) else y  # (b, 4+nc, A)
            if y.shape[1] != 4 + nc and y.shape[-1] == 4 + nc:  # RT-DETR: (b, queries, 4+nc), xywh in [0,1]
                y = torch.cat([y[..., :4] * a.imgsz, y[..., 4:]], -1).permute(0, 2, 1)
            y = torch.cat([y, y[:, 4 : 4 + nc]], 1)  # duplicate class probs as "mask" channels to keep them
            out = non_max_suppression(y, conf_thres=a.min_conf, iou_thres=a.nms_iou, agnostic=True,
                                      max_det=a.max_det, nc=nc, max_time_img=10.0)
        for j, (f, im, det) in enumerate(zip(chunk, ims, out)):
            ii = len(rec["img_name"])
            h, w = im.shape[:2]
            det = det.cpu().numpy()
            boxes = ops.scale_boxes((a.imgsz, a.imgsz), torch.tensor(det[:, :4]), (h, w)).numpy() if len(det) else np.zeros((0, 4))
            P = det[:, 6 : 6 + nc] if len(det) else np.zeros((0, nc))  # joint class probabilities
            conf = P.max(1) if len(P) else np.zeros(0)
            cum = np.flip(np.cumsum(np.flip(P, 1), 1), 1) if len(P) else np.zeros((0, nc))  # P(>=t)
            if not ordinal:
                cum = np.clip(cum, 0, 1)

            lp = labels[i0 + j]
            gt = np.loadtxt(lp, ndmin=2)[:, :5] if os.path.isfile(lp) and os.path.getsize(lp) else np.zeros((0, 5))
            g_cls = gt[:, 0].astype(int)
            xywh = gt[:, 1:5] * [w, h, w, h]
            g_box = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2] if len(gt) else np.zeros((0, 4))

            keep = conf >= a.det_conf  # deployment threshold for lesion-level matching
            iou_all = box_iou(g_box, boxes)
            pairs = greedy_match(iou_all[:, keep], a.match_iou)
            kidx = np.where(keep)[0]
            matched_g = set()
            for g, d in pairs:
                d = kidx[d]
                rec["les_img"].append(ii); rec["les_gt"].append(g_cls[g]); rec["les_p"].append(P[d]); rec["les_conf"].append(conf[d])
                matched_g.add(g)
            for g in range(len(g_cls)):
                if g not in matched_g:
                    rec["miss_img"].append(ii); rec["miss_gt"].append(g_cls[g])
            rec["n_fp"] += int(keep.sum() - len(pairs))

            # per GT lesion: best overlapping (any confidence) cumulative probability for each threshold
            for g in range(len(g_cls)):
                ov = iou_all[g] >= a.match_iou if len(boxes) else np.zeros(0, bool)
                rec["tgt_img"].append(ii); rec["tgt_grade"].append(g_cls[g])
                rec["tgt_score"].append([float(cum[ov, t].max()) if ov.any() else 0.0 for t in thr_grades])

            rec["img_name"].append(os.path.basename(f))
            rec["img_maxgt"].append(int(g_cls.max()) if len(g_cls) else -1)
            rec["img_score"].append([float(cum[:, t].max()) if len(cum) else 0.0 for t in thr_grades])
            fixed = int(P[keep].argmax(1).max()) if keep.any() else -1  # paper's rule: most severe argmax >= 0.25
            rec["img_fixed"].append(fixed)
        print(f"\r[eval] {min(i0 + a.batch, len(files))}/{len(files)}", end="", flush=True)
    print()

    cache = {k: np.asarray(v) for k, v in rec.items() if k != "n_fp"}
    cache["n_fp"] = np.asarray(rec["n_fp"])
    cache["les_p"] = cache["les_p"].reshape(-1, nc)
    cache["nc"] = np.asarray(nc)
    cache["ordinal"] = np.asarray(ordinal)
    cache["thr_grades"] = np.asarray(thr_grades)
    return cache


# =============================================================================================
# groups
# =============================================================================================
def build_groups(img_names, a) -> np.ndarray:
    stem = lambda s: os.path.splitext(os.path.basename(s))[0]  # noqa: E731
    if a.patient_map:
        m = {}
        with open(a.patient_map) as fh:
            for row in csv.DictReader(fh):
                m[stem(row["image"])] = row["patient"]
        missing = [n for n in img_names if stem(n) not in m]
        if missing:
            raise SystemExit(f"{len(missing)} images missing from patient map, e.g. {missing[:3]}")
        ids = [m[stem(n)] for n in img_names]
    elif a.patient_regex:
        rx = re.compile(a.patient_regex)
        ids = [rx.search(n).group(1) for n in img_names]
    else:
        print("[warn] no patient map: grouping by image (invalid if patients have several views)")
        ids = list(img_names)
    _, g = np.unique(ids, return_inverse=True)
    return g


# =============================================================================================
# analysis
# =============================================================================================
def agreement_metrics(c) -> dict:
    K = int(c["nc"])
    y = c["les_gt"].astype(int)
    P = c["les_p"]
    if len(y) == 0:
        return {}
    d = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    yhat = d.argmax(1)
    eg = (d * np.arange(K)).sum(1)
    conf = d.max(1)
    cm = np.zeros((K, K), int)
    np.add.at(cm, (y, yhat), 1)
    n_gt = len(y) + len(c["miss_gt"])
    return {
        "n_matched": int(len(y)),
        "detection_recall": float(len(y) / max(n_gt, 1)),
        "n_false_pos": int(c["n_fp"]),
        "accuracy": float((yhat == y).mean()),
        "within_one": float((np.abs(yhat - y) <= 1).mean()),
        "kappa_unweighted": weighted_kappa(y, yhat, K, "none"),
        "kappa_linear": weighted_kappa(y, yhat, K, "linear"),
        "kappa_quadratic": weighted_kappa(y, yhat, K, "quadratic"),
        "mae_argmax": float(np.abs(yhat - y).mean()),
        "mae_expected": float(np.abs(eg - y).mean()),
        "ece_top1": ece(conf, (yhat == y).astype(float)),
        "per_class_recall": [float((yhat[y == k] == k).mean()) if (y == k).any() else np.nan for k in range(K)],
        "confusion": cm.tolist(),
    }


def conformal_analysis(c, groups, a) -> dict:
    K = int(c["nc"])
    rng = np.random.default_rng(a.seed)
    thr = list(c["thr_grades"])
    y = c["les_gt"].astype(int)
    P = c["les_p"]
    d = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    les_g = groups[c["les_img"].astype(int)]
    S = {m: all_scores(d, m) for m in a.methods}

    img_scores = c["img_score"]  # (n_img, len(thr))
    img_max = c["img_maxgt"]
    tgt_img, tgt_grade, tgt_score = c["tgt_img"].astype(int), c["tgt_grade"].astype(int), c["tgt_score"]
    img_g = groups

    ug = np.unique(groups)
    res = {"sets": {}, "triage": {}, "fixed_rule": {}}
    acc_sets = {(m, al): [] for m in a.methods for al in a.alphas}
    acc_tri = {(t, al): [] for t in thr for al in a.alphas}
    acc_crc = {al: [] for al in a.alphas}

    for r in range(a.repeats):
        perm = rng.permutation(ug)
        cal_g = set(perm[: int(round(len(ug) * a.cal_frac))].tolist())
        cal_l = np.array([g in cal_g for g in les_g])
        cal_i = np.array([g in cal_g for g in img_g])

        for m in a.methods:
            for al in a.alphas:
                q = calibrate_sets(S[m][cal_l], y[cal_l], al, m, K)
                sets = predict_sets(S[m][~cal_l], q)
                acc_sets[(m, al)].append(set_metrics(sets, y[~cal_l], K))

        for ti, t in enumerate(thr):
            lab = (img_max >= t).astype(int)
            for al in a.alphas:
                lam = sensitivity_threshold(img_scores[cal_i & (lab == 1), ti], al)
                se, sp = sens_spec(img_scores[~cal_i, ti], lab[~cal_i], lam)
                acc_tri[(t, al)].append((se, sp, lam))

        # CRC: expected fraction of referral-grade (>= highest threshold) lesions missed per image
        tt = len(thr) - 1
        def per_image(mask_img):  # noqa: E306
            out = []
            for i in np.where(mask_img)[0]:
                sel = (tgt_img == i) & (tgt_grade >= thr[tt])
                if sel.any():
                    out.append(tgt_score[sel, tt])
            return out
        cal_ls, test_ls = per_image(cal_i), per_image(~cal_i)
        for al in a.alphas:
            lam = crc_fnr_threshold(cal_ls, al)
            lab = (img_max >= thr[tt]).astype(int)
            _, sp = sens_spec(img_scores[~cal_i, tt], lab[~cal_i], lam)
            acc_crc[al].append((fnr(test_ls, lam), sp, lam))

    def summ(vals):
        v = np.asarray(vals, float)
        return {"mean": float(np.nanmean(v)), "sd": float(np.nanstd(v)),
                "p05": float(np.nanpercentile(v, 5)), "p95": float(np.nanpercentile(v, 95))}

    for (m, al), lst in acc_sets.items():
        key = f"{m}@alpha={al}"
        res["sets"][key] = {
            "coverage": summ([x["coverage"] for x in lst]),
            "size": summ([x["size"] for x in lst]),
            "empty": summ([x["empty"] for x in lst]),
            "singleton": summ([x["singleton"] for x in lst]),
            "set_eq_D1D2": summ([x.get("set_eq_D1D2", np.nan) for x in lst]),
            "per_class_coverage": np.nanmean([x["per_class_coverage"] for x in lst], 0).tolist(),
            "per_class_size": np.nanmean([x["per_class_size"] for x in lst], 0).tolist(),
            "target_coverage": 1 - al,
        }
    for (t, al), lst in acc_tri.items():
        arr = np.asarray(lst, float)
        res["triage"][f"grade>={t}@alpha={al}"] = {
            "sensitivity": summ(arr[:, 0]), "specificity": summ(arr[:, 1]), "lambda": summ(arr[:, 2]),
            "target_sensitivity": 1 - al,
        }
    for al, lst in acc_crc.items():
        arr = np.asarray(lst, float)
        res["triage"][f"CRC_lesionFNR_grade>={thr[-1]}@alpha={al}"] = {
            "lesion_fnr": summ(arr[:, 0]), "specificity": summ(arr[:, 1]), "lambda": summ(arr[:, 2]),
            "target_fnr": al,
        }
    # fixed-threshold rule used in the CMPB draft (conf >= det_conf, most severe argmax grade)
    for t in thr:
        lab = (img_max >= t).astype(int)
        pred = (c["img_fixed"] >= t).astype(int)
        res["fixed_rule"][f"grade>={t}"] = {
            "sensitivity": float(pred[lab == 1].mean()) if (lab == 1).any() else np.nan,
            "specificity": float(1 - pred[lab == 0].mean()) if (lab == 0).any() else np.nan,
        }
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights")
    ap.add_argument("--data")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from-cache", default="")
    ap.add_argument("--patient-map", default="")
    ap.add_argument("--patient-regex", default="", help=r"e.g. '^(P\d+)_' if the id is in the file name")
    ap.add_argument("--preimport", default="")
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--min-conf", type=float, default=0.001)
    ap.add_argument("--det-conf", type=float, default=0.25)
    ap.add_argument("--nms-iou", type=float, default=0.45)
    ap.add_argument("--match-iou", type=float, default=0.5)
    ap.add_argument("--max-det", type=int, default=300)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--methods", nargs="+", default=["lac", "aps", "ordinal", "lac_cc"])
    ap.add_argument("--repeats", type=int, default=1000)
    ap.add_argument("--cal-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    if a.from_cache:
        c = dict(np.load(a.from_cache, allow_pickle=False))
    else:
        assert a.weights and a.data, "--weights and --data are required unless --from-cache"
        c = run_inference(a)
        np.savez_compressed(os.path.join(a.out, "cache.npz"), **c)

    groups = build_groups([str(n) for n in c["img_name"]], a)
    res = {
        "head": "ordinal" if bool(c["ordinal"]) else "flat",
        "n_images": int(len(c["img_name"])),
        "n_groups": int(len(np.unique(groups))),
        "agreement": agreement_metrics(c),
    }
    res.update(conformal_analysis(c, groups, a))
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    _print_summary(res)


def _print_summary(r):
    g = r["agreement"]
    print(f"\nhead={r['head']}  images={r['n_images']}  patients={r['n_groups']}")
    if g:
        print(f"matched lesions={g['n_matched']}  det.recall={g['detection_recall']:.3f}  "
              f"acc={g['accuracy']:.3f}  QWK={g['kappa_quadratic']:.3f}  linear-k={g['kappa_linear']:.3f}  "
              f"MAE={g['mae_argmax']:.3f}  ECE={g['ece_top1']:.3f}")
    print("\nprediction sets (test half, mean over splits)")
    for k, v in r["sets"].items():
        print(f"  {k:22s} cov={v['coverage']['mean']:.3f} (target {v['target_coverage']:.2f})  "
              f"size={v['size']['mean']:.2f}  {{D1,D2}}={v['set_eq_D1D2']['mean']:.3f}")
    print("\ntriage")
    for k, v in r["triage"].items():
        main_k = "sensitivity" if "sensitivity" in v else "lesion_fnr"
        print(f"  {k:34s} {main_k}={v[main_k]['mean']:.3f}  spec={v['specificity']['mean']:.3f}")
    for k, v in r["fixed_rule"].items():
        print(f"  fixed-rule {k:23s} sens={v['sensitivity']:.3f}  spec={v['specificity']:.3f}")


if __name__ == "__main__":
    main()

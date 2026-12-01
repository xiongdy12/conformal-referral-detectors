#!/usr/bin/env python
"""External shift test on the public DentalAI dataset (2,495 intraoral photos, CC BY 4.0).

DentalAI labels caries / cavity / crack / tooth, not ICDAS grades. A photograph is treated as
"needs referral" when it contains at least one *cavity* object (cavitated lesion); *caries*
(any lesion) is reported as a secondary target. No patient IDs exist, so this is image-level.

Step 1 (GPU) - score every DentalAI image with each trained checkpoint:
    python external_dentalai.py infer --root ~/dentalai --runs runs/ordinal --out results_ext --device 0

Step 2 (CPU) - transfer vs local recalibration:
    python external_dentalai.py analyse --ext results_ext --src results --out results/extra
"""
from __future__ import annotations

import argparse, csv, glob, math, os, re, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
NAME = re.compile(r"^(?P<v>.+)_(?P<h>flat|ordinal)_(?P<l>hard|soft)_s(?P<s>\d+)$")
THR = (1, 3, 5)
A, D, R = 0.1, 0.1, 500


# ------------------------------------------------------------------ step 1: inference
def read_names(root):
    import yaml
    y = yaml.safe_load(open(os.path.join(root, "data.yaml")))
    names = y["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    low = [n.lower() for n in names]
    return names, low.index("cavity"), low.index("caries")


def infer(a):
    import cv2, torch
    import ordinal_icdas  # noqa: F401  (registers custom classes for unpickling)
    from ordinal_icdas.ordinal import is_ordinal
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression

    names, i_cav, i_car = read_names(a.root)
    files = sorted(f for f in glob.glob(os.path.join(a.root, "*", "images", "*")) if f.lower().endswith(IMG_EXT))
    print(f"[ext] {len(files)} images; classes {names}")
    has_cav, has_car = [], []
    for f in files:
        lp = re.sub(r"[/\\]images[/\\]", os.sep + "labels" + os.sep, os.path.splitext(f)[0]) + ".txt"
        cls = [int(ln.split()[0]) for ln in open(lp)] if os.path.isfile(lp) else []
        has_cav.append(i_cav in cls); has_car.append(i_car in cls or i_cav in cls)
    has_cav, has_car = np.array(has_cav), np.array(has_car)
    print(f"[ext] images with cavity: {has_cav.sum()}, with caries or cavity: {has_car.sum()}")

    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    lb = LetterBox(new_shape=(a.imgsz, a.imgsz), auto=False, stride=32)
    os.makedirs(a.out, exist_ok=True)
    weights = sorted(glob.glob(os.path.join(a.runs, "*", "weights", "best.pt")))
    for w in weights:
        run = os.path.basename(os.path.dirname(os.path.dirname(w)))
        if not NAME.match(run):
            continue
        dst = os.path.join(a.out, run, "ext_cache.npz")
        if os.path.exists(dst):
            print("[ext] skip", run); continue
        model = YOLO(w).model.float().eval().to(device)
        ordinal, nc = is_ordinal(model), model.model[-1].nc
        score, fixed = [], []
        for i0 in range(0, len(files), a.batch):
            chunk = files[i0:i0 + a.batch]
            ims = [cv2.imread(f) for f in chunk]
            x = np.stack([lb(image=im)[..., ::-1].transpose(2, 0, 1) for im in ims])
            x = torch.from_numpy(np.ascontiguousarray(x)).to(device).float() / 255.0
            with torch.no_grad():
                y = model(x)
                y = y[0] if isinstance(y, (list, tuple)) else y
                if y.shape[1] != 4 + nc and y.shape[-1] == 4 + nc:  # RT-DETR: (b, queries, 4+nc), xywh in [0,1]
                    y = torch.cat([y[..., :4] * a.imgsz, y[..., 4:]], -1).permute(0, 2, 1)
                y = torch.cat([y, y[:, 4:4 + nc]], 1)
                out = non_max_suppression(y, conf_thres=0.001, iou_thres=0.45, agnostic=True, max_det=300, nc=nc, max_time_img=10.0)
            for det in out:
                det = det.cpu().numpy()
                P = det[:, 6:6 + nc] if len(det) else np.zeros((0, nc))
                cum = np.flip(np.cumsum(np.flip(P, 1), 1), 1) if len(P) else np.zeros((0, nc))
                if not ordinal:
                    cum = np.clip(cum, 0, 1)
                score.append([float(cum[:, t].max()) if len(cum) else 0.0 for t in THR])
                keep = P.max(1) >= 0.25 if len(P) else np.zeros(0, bool)
                fixed.append(int(P[keep].argmax(1).max()) if keep.any() else -1)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        np.savez_compressed(dst, img_name=np.array([os.path.basename(f) for f in files]),
                            img_score=np.array(score), img_fixed=np.array(fixed),
                            has_cavity=has_cav, has_caries=has_car)
        print(f"[ext] {run}: done")
        del model; torch.cuda.empty_cache()


# ------------------------------------------------------------------ step 2: analysis
def k_conf(n): return math.floor(A * (n + 1))


def k_pac(n):
    from scipy.stats import beta
    ks = np.arange(1, n + 1); ok = beta.sf(A, ks, n - ks + 1) <= D
    return int(ks[ok].max()) if ok.any() else 0


def lam(pos, k): return -np.inf if k < 1 else np.sort(pos)[k - 1]


def auroc(s, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def rates(s, y, l):
    pr = s >= l
    return pr[y].mean(), (~pr[~y]).mean()


def analyse(a):
    rng = np.random.default_rng(0)
    rows_t, rows_r = [], []
    targets = {"cavity": ("has_cavity", 2, 5), "caries": ("has_caries", 1, 3)}
    for f in sorted(glob.glob(os.path.join(a.ext, "*", "ext_cache.npz"))):
        run = os.path.basename(os.path.dirname(f)); m = NAME.match(run)
        e = np.load(f)
        src = np.load(os.path.join(a.src, run, "cache.npz"))
        for tname, (key, col, grade) in targets.items():
            y = e[key].astype(bool); s = e["img_score"][:, col]
            # transfer: thresholds calibrated on ALL source test positives, applied unchanged
            sp = src["img_score"][:, col][src["img_maxgt"] >= grade]
            fx = e["img_fixed"] >= grade
            row = [run, m["v"], m["h"], m["l"], m["s"], tname, f"{auroc(s, y):.3f}",
                   f"{fx[y].mean():.3f}", f"{(~fx[~y]).mean():.3f}"]
            for k in (k_conf(len(sp)), k_pac(len(sp))):
                se, spc = rates(s, y, lam(sp, k)); row += [f"{se:.3f}", f"{spc:.3f}"]
            rows_t.append(row)
            # local recalibration with m external positives
            pos_idx = np.where(y)[0]
            for mm in (9, 10, 15, 22, 30, 50, 100, 200):
                if mm > len(pos_idx) - 20:
                    continue
                acc = {"conformal": [], "pac": []}
                for _ in range(R):
                    cal = rng.choice(pos_idx, mm, replace=False)
                    ev = np.ones(len(y), bool); ev[cal] = False
                    for name, k in (("conformal", k_conf(mm)), ("pac", k_pac(mm))):
                        acc[name].append(rates(s[ev], y[ev], lam(s[cal], k)))
                for name, v in acc.items():
                    v = np.array(v)
                    rows_r.append([run, m["v"], m["h"], m["l"], m["s"], tname, mm, name,
                                   f"{v[:, 0].mean():.3f}", f"{(v[:, 0] < 1 - A).mean():.3f}", f"{v[:, 1].mean():.3f}"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "external_transfer.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "variant", "head", "labels", "seed", "target", "AUROC", "fixed_sens", "fixed_spec",
                    "src_conformal_sens", "src_conformal_spec", "src_pac_sens", "src_pac_spec"])
        w.writerows(rows_t)
    with open(os.path.join(a.out, "external_recal.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "variant", "head", "labels", "seed", "target", "n_pos_cal", "method", "sens",
                    "P(sens<0.9)", "spec"])
        w.writerows(rows_r)
    print("wrote external_transfer.csv and external_recal.csv to", a.out)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("infer")
    q.add_argument("--root", required=True); q.add_argument("--runs", default="runs/ordinal")
    q.add_argument("--out", default="results_ext"); q.add_argument("--device", default="0")
    q.add_argument("--imgsz", type=int, default=640); q.add_argument("--batch", type=int, default=32)
    q = sub.add_parser("analyse")
    q.add_argument("--ext", default="results_ext"); q.add_argument("--src", default="results")
    q.add_argument("--out", default="results/extra")
    a = p.parse_args()
    infer(a) if a.cmd == "infer" else analyse(a)


if __name__ == "__main__":
    main()

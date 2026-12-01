#!/usr/bin/env python
"""Second external test on AlphaDent (Sosnin et al. 2025; Zenodo 10.5281/zenodo.16582489, CC BY 4.0).

AlphaDent: DSLR intraoral photographs of 295 patients with polygon labels for 9 classes
(abrasion, filling, crown, caries 1-6). Caries classes are LOCATION classes (Black), not
severity, so the referral target here is "photograph / patient with any caries".
File names carry the patient id (p001_F_32_001.jpg), so - unlike DentalAI - recalibration can be
done by PATIENT. Only the labelled train + valid parts are used (test labels are closed).

Step 1 (GPU): python external_alphadent.py infer   --root ~/alphadent/AlphaDent --runs runs/ordinal --device 5
Step 2 (CPU): python external_alphadent.py analyse --ext results_alphadent --src results --out results/extra
"""
from __future__ import annotations

import argparse, csv, glob, math, os, re, sys, warnings
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
NAME = re.compile(r"^(?P<v>.+)_(?P<h>flat|ordinal)_(?P<l>hard|soft)_s(?P<s>\d+)$")
PAT = re.compile(r"^(p\d+)_", re.I)
THR = (1, 3, 5)           # columns of img_score: P(>=D1), P(>=D3), P(>=D5)
A, D, R = 0.1, 0.1, 500


def find_root(root):
    """Accept either the folder that contains images/ and labels/ or any parent of it."""
    for d in [root] + sorted(glob.glob(os.path.join(root, "**"), recursive=True)):
        if os.path.isdir(os.path.join(d, "images", "train")) and os.path.isdir(os.path.join(d, "labels", "train")):
            return d
    sys.exit(f"no images/train + labels/train under {root}")


def class_names(root):
    import yaml
    ys = glob.glob(os.path.join(root, "*.yaml")) + glob.glob(os.path.join(root, "..", "*.yaml"))
    for y in ys:
        names = yaml.safe_load(open(y)).get("names")
        if names:
            return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    sys.exit("class-name yaml not found")


# ------------------------------------------------------------------ step 1: inference
def infer(a):
    import cv2, torch
    import ordinal_icdas  # noqa: F401
    from ordinal_icdas.ordinal import is_ordinal
    from ultralytics import YOLO
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils.nms import non_max_suppression

    root = find_root(os.path.expanduser(a.root))
    names = class_names(root)
    car = [i for i, n in enumerate(names) if "caries" in str(n).lower()]
    print(f"[alphadent] root {root}\n[alphadent] classes {names}; caries ids {car}")
    files, pid, has_car, n_car = [], [], [], []
    for split in ("train", "valid"):
        for f in sorted(glob.glob(os.path.join(root, "images", split, "*"))):
            if not f.lower().endswith(IMG_EXT):
                continue
            m = PAT.match(os.path.basename(f))
            if not m:
                continue
            lp = os.path.join(root, "labels", split, os.path.splitext(os.path.basename(f))[0] + ".txt")
            cls = [int(float(ln.split()[0])) for ln in open(lp) if ln.strip()] if os.path.isfile(lp) else []
            k = sum(c in car for c in cls)
            files.append(f); pid.append(m.group(1).lower()); has_car.append(k > 0); n_car.append(k)
    pid, has_car = np.array(pid), np.array(has_car)
    pp = {p: has_car[pid == p].any() for p in np.unique(pid)}
    print(f"[alphadent] {len(files)} images, {len(pp)} patients; images with caries {has_car.sum()}, "
          f"patients with caries {sum(pp.values())}")

    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")
    lb = LetterBox(new_shape=(a.imgsz, a.imgsz), auto=False, stride=32)
    for w in sorted(glob.glob(os.path.join(a.runs, "*", "weights", "best.pt"))):
        run = os.path.basename(os.path.dirname(os.path.dirname(w)))
        if not NAME.match(run):
            continue
        dst = os.path.join(a.out, run, "ext_cache.npz")
        if os.path.exists(dst):
            print("[alphadent] skip", run); continue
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
                if y.shape[1] != 4 + nc and y.shape[-1] == 4 + nc:  # RT-DETR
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
        np.savez_compressed(dst, img_name=np.array([os.path.basename(f) for f in files]), patient=pid,
                            img_score=np.array(score), img_fixed=np.array(fixed), has_caries=has_car,
                            n_caries=np.array(n_car))
        print(f"[alphadent] {run}: done")
        del model; torch.cuda.empty_cache()


# ------------------------------------------------------------------ step 2: analysis
def k_conf(n): return math.floor(A * (n + 1))


def k_pac(n):
    from scipy.stats import beta
    ks = np.arange(1, n + 1); ok = beta.sf(A, ks, n - ks + 1) <= D
    return int(ks[ok].max()) if ok.any() else 0


def lam(pos, k): return np.inf if k < 1 else np.sort(pos)[k - 1]


def auroc(s, y):
    from scipy.stats import rankdata
    y = np.asarray(y, bool); r = rankdata(s); n1, n0 = y.sum(), (~y).sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else float("nan")


def rates(s, y, l):
    pr = s >= l if np.isfinite(l) else np.ones(len(s), bool)  # no finite threshold -> refer everyone
    return pr[y].mean() if y.any() else np.nan, (~pr[~y]).mean() if (~y).any() else np.nan


def per_patient(pid, s, y):
    u = np.unique(pid)
    return u, np.array([s[pid == p].max() for p in u]), np.array([y[pid == p].any() for p in u])


def analyse(a):
    rng = np.random.default_rng(0)
    rows_t, rows_r = [], []
    for f in sorted(glob.glob(os.path.join(a.ext, "*", "ext_cache.npz"))):
        run = os.path.basename(os.path.dirname(f)); m = NAME.match(run)
        e = np.load(f); src = np.load(os.path.join(a.src, run, "cache.npz"))
        y, pid = e["has_caries"].astype(bool), e["patient"]
        for col, grade in enumerate(THR):
            s = e["img_score"][:, col]
            up, sp_pat, yp = per_patient(pid, s, y)
            srcpos = src["img_score"][:, col][src["img_maxgt"] >= grade]
            fx = e["img_fixed"] >= grade
            fxp = np.array([fx[pid == p].any() for p in up])
            row = [run, m["v"], m["h"], m["l"], m["s"], f"P(>=D{grade})",
                   f"{auroc(s, y):.3f}", f"{auroc(sp_pat, yp):.3f}",
                   f"{fx[y].mean():.3f}", f"{(~fx[~y]).mean():.3f}", f"{fxp[yp].mean():.3f}", f"{(~fxp[~yp]).mean():.3f}"]
            for k in (k_conf(len(srcpos)), k_pac(len(srcpos))):
                l = lam(srcpos, k)
                row += [f"{v:.3f}" for v in rates(s, y, l) + rates(sp_pat, yp, l)]
            rows_t.append(row)
            # local recalibration BY PATIENT: draw patients until m positive patients are in the calibration set
            pos_p = np.where(yp)[0]
            for mm in (5, 9, 15, 22, 30, 50):
                if mm > len(pos_p) - 20:
                    continue
                acc = {"conformal": [], "pac": []}
                for _ in range(R):
                    order = rng.permutation(len(up)); cum_pos = np.cumsum(yp[order])
                    cal = order[: int(np.searchsorted(cum_pos, mm)) + 1]
                    calp = np.zeros(len(up), bool); calp[cal] = True
                    cal_scores = sp_pat[calp & yp]                       # patient-level calibration scores
                    ev_img = ~np.isin(pid, up[calp])
                    for name, k in (("conformal", k_conf(mm)), ("pac", k_pac(mm))):
                        l = lam(cal_scores, k)
                        acc[name].append(rates(sp_pat[~calp], yp[~calp], l) + rates(s[ev_img], y[ev_img], l))
                for name, v in acc.items():
                    v = np.array(v, float)
                    rows_r.append([run, m["v"], m["h"], m["l"], m["s"], f"P(>=D{grade})", mm, name,
                                   f"{np.nanmean(v[:, 0]):.3f}", f"{np.nanmean(v[:, 0] < 1 - A):.3f}", f"{np.nanmean(v[:, 1]):.3f}",
                                   f"{np.nanmean(v[:, 2]):.3f}", f"{np.nanmean(v[:, 3]):.3f}"])
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "alphadent_transfer.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "variant", "head", "labels", "seed", "score", "AUROC_img", "AUROC_patient",
                    "fixed_sens_img", "fixed_spec_img", "fixed_sens_pat", "fixed_spec_pat",
                    "srcconf_sens_img", "srcconf_spec_img", "srcconf_sens_pat", "srcconf_spec_pat",
                    "srcpac_sens_img", "srcpac_spec_img", "srcpac_sens_pat", "srcpac_spec_pat"])
        w.writerows(rows_t)
    with open(os.path.join(a.out, "alphadent_recal.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "variant", "head", "labels", "seed", "score", "n_pos_patients_cal", "method",
                    "sens_patient", "P(sens_patient<0.9)", "spec_patient", "sens_img", "spec_img"])
        w.writerows(rows_r)
    print("wrote alphadent_transfer.csv and alphadent_recal.csv to", a.out)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("infer")
    q.add_argument("--root", required=True); q.add_argument("--runs", default="runs/ordinal")
    q.add_argument("--out", default="results_alphadent"); q.add_argument("--device", default="0")
    q.add_argument("--imgsz", type=int, default=640); q.add_argument("--batch", type=int, default=16)
    q = sub.add_parser("analyse")
    q.add_argument("--ext", default="results_alphadent"); q.add_argument("--src", default="results")
    q.add_argument("--out", default="results/extra")
    a = p.parse_args()
    infer(a) if a.cmd == "infer" else analyse(a)


if __name__ == "__main__":
    main()

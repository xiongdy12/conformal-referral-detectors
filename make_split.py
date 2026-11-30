#!/usr/bin/env python
"""Rebuild a patient-level, class-stratified 70/20/10 split from a Roboflow YOLO export.

Patient reconstruction (file names of the Faizan Ahmed et al. 2025 dataset):
  * "anonymous_003-008-567-00_<ms>_<View>"  (or with "_" separators)  -> patient = 003-008-567
  * "anonymous-<view>View-<ms>"  (no patient code)                    -> grouped by capture time:
        sorted by timestamp, a new patient starts when the gap to the previous photo exceeds
        --gap seconds OR when the same view would appear twice in the current group
  * anything else -> its own group

Split: among --perms random permutations of patients, cumulative assignment to 70/20/10 (by
image count); keep the permutation whose per-split class proportions deviate least from the
overall proportions while every class is present in every split (as described in the paper).

Output (--out): images/{train,val,test} (hard links or copies, file names without the Roboflow
".rf.<hash>" suffix), labels/{train,val,test} as axis-aligned boxes (polygons converted to their
enclosing box, as in the paper), labels_polygon/ (original polygons), data.yaml, patients.csv,
split_table.csv.

    python make_split.py --src ~/dental-caries-noaug --out ~/icdas_patient_split
"""

import argparse
import collections
import csv
import os
import re
import shutil

import numpy as np

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
RF = re.compile(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+$|\.rf\.[0-9a-f]+$", re.I)
RX_ID = re.compile(r"anonymous_(\d+)[-_](\d+)[-_](\d+)[-_](\d+)_(\d{13})_(\w+?_View)")
RX_TS = re.compile(r"-(\w+?View)-(\d{13})")


def collect(src):
    """stem -> (image_path, label_path). Duplicated stems (augmented copies) are reported."""
    items, dups = {}, collections.Counter()
    for root, _, files in os.walk(src):
        if os.path.basename(root) != "images":
            continue
        for f in files:
            if not f.lower().endswith(IMG_EXT):
                continue
            stem = RF.sub("", os.path.splitext(f)[0])
            lab = os.path.join(os.path.dirname(root), "labels", os.path.splitext(f)[0] + ".txt")
            if stem in items:
                dups[stem] += 1
                continue
            items[stem] = (os.path.join(root, f), lab)
    return items, dups


def patients(stems, gap):
    pid = {}
    ts_rows = []
    for s in stems:
        if m := RX_ID.search(s):
            pid[s] = "P" + "-".join(str(int(x)) for x in m.groups()[:3])
        elif m := RX_TS.search(s):
            ts_rows.append((int(m.group(2)), m.group(1), s))
        else:
            pid[s] = "X_" + s
    ts_rows.sort()
    g, last, views = -1, None, set()
    for t, v, s in ts_rows:
        if last is None or (t - last) / 1000 > gap or v in views:
            g, views = g + 1, set()
        views.add(v)
        last = t
        pid[s] = f"T{g:04d}"
    return pid


def to_boxes(label_path):
    """YOLO label lines -> box lines. Polygon lines (cls x1 y1 x2 y2 ...) become enclosing boxes."""
    out = []
    if not os.path.isfile(label_path):
        return out
    for ln in open(label_path):
        v = ln.split()
        if not v:
            continue
        c, xy = int(float(v[0])), np.array(v[1:], float)
        if len(xy) == 4:
            out.append((c, *xy))
        elif len(xy) >= 6 and len(xy) % 2 == 0:
            xs, ys = xy[0::2].clip(0, 1), xy[1::2].clip(0, 1)
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            if x1 > x0 and y1 > y0:
                out.append((c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
    return out


def class_counts(label_path, nc):
    c = np.zeros(nc, int)
    if os.path.isfile(label_path):
        for ln in open(label_path):
            if ln.strip():
                c[int(float(ln.split()[0]))] += 1
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Roboflow YOLO export WITHOUT augmentation")
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="D0,D1,D2,D3,D4,D5,D6")
    ap.add_argument("--gap", type=float, default=180, help="seconds between photos of different patients")
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.7, 0.2, 0.1])
    ap.add_argument("--perms", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="copy files instead of hard-linking")
    ap.add_argument("--allow-duplicates", action="store_true")
    a = ap.parse_args()
    names = a.names.split(",")
    nc = len(names)

    items, dups = collect(os.path.expanduser(a.src))
    print(f"unique images: {len(items)}")
    if dups and not a.allow_duplicates:
        raise SystemExit(f"{len(dups)} stems appear more than once (augmented export?), e.g. "
                         f"{list(dups)[:3]}. Export a version WITHOUT augmentation, or pass --allow-duplicates.")

    pid = patients(items, a.gap)
    by_p = collections.defaultdict(list)
    for s, p in pid.items():
        by_p[p].append(s)
    P = sorted(by_p)
    cc = {s: class_counts(items[s][1], nc) for s in items}
    pc = np.array([sum(cc[s] for s in by_p[p]) for p in P])  # (patients, nc)
    pn = np.array([len(by_p[p]) for p in P])
    total = pc.sum(0)
    overall = total / total.sum()
    print(f"patients: {len(P)}  (with code: {sum(p.startswith('P') for p in P)}, "
          f"time-grouped: {sum(p.startswith('T') for p in P)}, other: {sum(p.startswith('X') for p in P)})")

    rng = np.random.default_rng(a.seed)
    cut = np.cumsum(a.ratios)[:2] * pn.sum()
    best, best_dev = None, np.inf
    for _ in range(a.perms):
        order = rng.permutation(len(P))
        cum = np.cumsum(pn[order])
        assign = np.empty(len(P), int)
        assign[order] = np.searchsorted(cut, cum, side="left").clip(0, 2)
        sc = np.stack([pc[assign == k].sum(0) for k in range(3)])
        if (sc == 0).any():
            continue
        dev = np.abs(sc / sc.sum(1, keepdims=True) - overall).sum()
        if dev < best_dev:
            best, best_dev = assign.copy(), dev
    if best is None:
        raise SystemExit("no permutation had every class in every split")

    splits = ["train", "val", "test"]
    out = os.path.expanduser(a.out)
    for sp in splits:
        os.makedirs(os.path.join(out, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(out, "labels", sp), exist_ok=True)
    put = shutil.copy2 if a.copy else os.link
    rows = []
    for i, p in enumerate(P):
        sp = splits[best[i]]
        for s in by_p[p]:
            img, lab = items[s]
            ext = os.path.splitext(img)[1]
            dst_i = os.path.join(out, "images", sp, s + ext)
            dst_l = os.path.join(out, "labels", sp, s + ".txt")
            if os.path.exists(dst_i):
                os.remove(dst_i)
            try:
                put(img, dst_i)
            except OSError:
                shutil.copy2(img, dst_i)
            with open(dst_l, "w") as fh:  # enclosing boxes (polygons converted, as in the paper)
                fh.writelines(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in to_boxes(lab))
            if os.path.isfile(lab):  # keep the original polygons for future segmentation work
                os.makedirs(os.path.join(out, "labels_polygon", sp), exist_ok=True)
                shutil.copy2(lab, os.path.join(out, "labels_polygon", sp, s + ".txt"))
            rows.append((s + ext, p, sp))

    with open(os.path.join(out, "patients.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "patient", "split"])
        w.writerows(rows)
    with open(os.path.join(out, "data.yaml"), "w") as fh:
        fh.write(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        fh.write("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))

    hdr = ["split", "patients", "images", "%"] + names
    tab = []
    for k, sp in enumerate(splits):
        m = best == k
        tab.append([sp, int(m.sum()), int(pn[m].sum()), round(100 * pn[m].sum() / pn.sum(), 1)] + pc[m].sum(0).tolist())
    tab.append(["total", len(P), int(pn.sum()), 100.0] + total.tolist())
    with open(os.path.join(out, "split_table.csv"), "w", newline="") as fh:
        csv.writer(fh).writerows([hdr] + tab)
    print(f"\nbest deviation = {best_dev:.4f}")
    print("\t".join(hdr))
    for r in tab:
        print("\t".join(map(str, r)))
    print(f"\nwritten -> {out}  (data.yaml, patients.csv, split_table.csv)")


if __name__ == "__main__":
    main()

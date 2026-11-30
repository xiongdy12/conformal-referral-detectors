#!/usr/bin/env python
"""Aggregate results/*/results.json (+ optional Ultralytics test mAP) into paper-ready CSV tables.

Run names must follow  <variant>_<head>_<labels>_s<seed>, e.g. effb0_ordinal_soft_s1.
Outputs (in --results):
    table_agreement.csv   mAP, QWK, MAE, ECE ... mean +- sd over seeds   (E1/E2, 2x2 ablation)
    table_conformal.csv   coverage / set size / {D1,D2} rate per method and alpha   (E3)
    table_triage.csv      guaranteed-sensitivity triage vs the fixed-threshold rule  (E3)
    per_run.csv           every run, every metric
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NAME = re.compile(r"^(?P<variant>.+)_(?P<head>flat|ordinal)_(?P<labels>hard|soft)_s(?P<seed>\d+)$")


def ultra_map(weights, data, device, preimport):
    import ordinal_icdas  # noqa: F401
    from ultralytics import YOLO

    for m in filter(None, preimport.split(",")):
        __import__(m)
    r = YOLO(weights).val(data=data, split="test", device=device, plots=False, verbose=False)
    return float(r.box.map50), float(r.box.map), [float(x) for x in r.box.maps]


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x, ddof=1) if len(x) > 1 else 0:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", default="runs/ordinal")
    ap.add_argument("--data", default="")
    ap.add_argument("--device", default="0")
    ap.add_argument("--preimport", default="")
    a = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(a.results, "*", "results.json"))):
        name = os.path.basename(os.path.dirname(f))
        m = NAME.match(name)
        if not m:
            continue
        r = json.load(open(f))
        row = dict(m.groupdict(), name=name)
        g = r["agreement"]
        for k in ("accuracy", "within_one", "kappa_linear", "kappa_quadratic", "mae_argmax", "mae_expected",
                  "ece_top1", "detection_recall"):
            row[k] = g.get(k, np.nan)
        for k, v in r["sets"].items():
            for q in ("coverage", "size", "set_eq_D1D2"):
                row[f"{k}:{q}"] = v[q]["mean"]
            row[f"{k}:size_D1"] = v["per_class_size"][1]
            row[f"{k}:size_D2"] = v["per_class_size"][2]
            row[f"{k}:size_D5"] = v["per_class_size"][5]
        for k, v in r["triage"].items():
            for q in ("sensitivity", "lesion_fnr", "specificity"):
                if q in v:
                    row[f"{k}:{q}"] = v[q]["mean"]
        for k, v in r["fixed_rule"].items():
            row[f"fixed_{k}:sensitivity"] = v["sensitivity"]
            row[f"fixed_{k}:specificity"] = v["specificity"]
        w = os.path.join(a.runs, name, "weights", "best.pt")
        if a.data and os.path.isfile(w):
            cache = os.path.join(os.path.dirname(f), "map.json")
            if not os.path.isfile(cache):
                json.dump(dict(zip(("map50", "map", "maps"), ultra_map(w, a.data, a.device, a.preimport))), open(cache, "w"))
            mp = json.load(open(cache))
            row["mAP50"], row["mAP50_95"] = mp["map50"], mp["map"]
            row["AP50_95_D2"] = mp["maps"][2] if len(mp["maps"]) > 2 else np.nan
        rows.append(row)

    if not rows:
        raise SystemExit("no results found")
    import csv

    keys = sorted({k for r in rows for k in r})
    first = ["name", "variant", "head", "labels", "seed"]
    keys = first + [k for k in keys if k not in first]
    with open(os.path.join(a.results, "per_run.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)

    groups = {}
    for r in rows:
        groups.setdefault((r["variant"], r["head"], r["labels"]), []).append(r)

    def write(fname, cols):
        with open(os.path.join(a.results, fname), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["variant", "head", "labels", "n_seeds"] + cols)
            for (v, h, l), rs in sorted(groups.items()):
                w.writerow([v, h, l, len(rs)] + [ms([r.get(c, np.nan) for r in rs]) for c in cols])
        print(f"wrote {fname}")

    write("table_agreement.csv", ["mAP50", "mAP50_95", "AP50_95_D2", "accuracy", "within_one", "kappa_linear",
                                  "kappa_quadratic", "mae_argmax", "mae_expected", "ece_top1", "detection_recall"])
    set_cols = sorted(k for k in keys if k.split("@")[0] in ("lac", "aps", "ordinal", "lac_cc"))
    write("table_conformal.csv", set_cols)
    tri_cols = sorted(k for k in keys if k.startswith(("grade>=", "CRC_", "fixed_")))
    write("table_triage.csv", tri_cols)


if __name__ == "__main__":
    main()

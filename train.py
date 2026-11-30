#!/usr/bin/env python
"""Train one YOLOv12 variant with a flat or ordinal head, hard or soft labels.

Example (EfficientNet-B0 + PANet, ordinal head, soft labels, seed 0, tuned hyper-parameters):
    python train.py --model cfg/effb0_panet.yaml --data ~/icdas_patient_split/data.yaml --head ordinal \
        --label-matrix label_matrix.npy --seed 0 --name effb0_ordinal_soft_s0 \
        --hyp tune/effb0/best_hyperparameters.json --device 7

If your custom backbones (EfficientNet-B0 / MobileNetV3) are registered in your own module, pass
--preimport my_modules  (the module is imported before the model is built).
"""

import argparse
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="model yaml (fresh) or .pt (fine-tune)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--head", choices=["flat", "ordinal"], default="ordinal")
    ap.add_argument("--label-matrix", default="", help="KxK .npy soft-label matrix (empty = hard labels)")
    ap.add_argument("--no-prior-init", action="store_true", help="init ordinal step biases to 0 instead of class prior")
    ap.add_argument("--preimport", default="", help="comma-separated modules to import first (custom layers)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.005)
    ap.add_argument("--lrf", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--box", type=float, default=7.5)
    ap.add_argument("--cls", type=float, default=0.5)
    ap.add_argument("--dfl", type=float, default=1.5)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--project", default="runs/ordinal")
    ap.add_argument("--name", required=True)
    ap.add_argument("--pretrained", default="", help="optional weights to load into a yaml model")
    ap.add_argument("--hyp", default="", help="best_hyperparameters.json from tune.py (overrides the flags)")
    args, extra = ap.parse_known_args()
    if args.hyp:
        import json

        for k, v in json.load(open(args.hyp)).items():
            setattr(args, k, v)

    for m in filter(None, args.preimport.split(",")):
        importlib.import_module(m)

    os.environ["ORD_HEAD"] = args.head
    os.environ["ORD_LABEL_MATRIX"] = os.path.abspath(args.label_matrix) if args.label_matrix else ""
    os.environ["ORD_PRIOR_INIT"] = "0" if args.no_prior_init else "1"

    from ultralytics import YOLO

    from ordinal_icdas import OrdinalTrainer

    overrides = dict(
        data=args.data, epochs=args.epochs, patience=args.patience, imgsz=args.imgsz, batch=args.batch,
        optimizer="AdamW", lr0=args.lr0, lrf=args.lrf, weight_decay=args.weight_decay,
        box=args.box, cls=args.cls, dfl=args.dfl, seed=args.seed, deterministic=True,
        device=args.device, workers=args.workers, project=args.project, name=args.name, exist_ok=True,
        pretrained=args.pretrained or False,
        close_mosaic=50, cache="disk", amp=True,  # same as the final trainings in the CMPB notebooks
    )
    # pass-through for any other Ultralytics arg, e.g.  close_mosaic=0 amp=True
    for kv in extra:
        k, v = kv.lstrip("-").split("=", 1)
        overrides[k] = type(overrides[k])(v) if k in overrides and overrides[k] is not None else _auto(v)

    model = YOLO(args.model, task="detect")
    model.train(trainer=OrdinalTrainer, **overrides)


def _auto(v):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Train one additional detector family (flat head, hard labels) on the same patient-level split.

Used to test whether the referral results depend on the detector family:
    yolov8n  - YOLOv8 nano (COCO-pretrained)
    yolo11n  - YOLO11 nano (COCO-pretrained)
    rtdetrl  - RT-DETR-L, a transformer detector without anchors (COCO-pretrained)

Default Ultralytics hyper-parameters are used on purpose (no tuning): the aim is a family
check, not the best accuracy. The run name follows <family>_flat_hard_s<seed>, so evaluate.py,
external_dentalai.py and every analysis_*.py script pick the runs up automatically.

    python train_family.py --family yolo11n --seed 0 --device 5
"""
import argparse
import os

FAMILIES = {
    "yolov8n": ("yolov8n.pt", "YOLO"),
    "yolo11n": ("yolo11n.pt", "YOLO"),
    "rtdetrl": ("rtdetr-l.pt", "RTDETR"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, choices=list(FAMILIES))
    ap.add_argument("--data", default=os.path.expanduser("~/icdas_patient_split/data.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--project", default="runs/ordinal")
    a = ap.parse_args()

    import ultralytics

    weights, cls = FAMILIES[a.family]
    model = getattr(ultralytics, cls)(weights)
    extra = {}
    if a.family == "rtdetrl":  # settings recommended for RT-DETR fine-tuning
        extra = dict(optimizer="AdamW", lr0=1e-4, lrf=0.1, weight_decay=1e-4, warmup_epochs=3)
    model.train(
        data=a.data, epochs=a.epochs, patience=a.patience, imgsz=640, batch=a.batch,
        seed=a.seed, deterministic=True, device=a.device, workers=a.workers,
        project=a.project, name=f"{a.family}_flat_hard_s{a.seed}", exist_ok=True,
        amp=True, **extra,
    )


if __name__ == "__main__":
    main()

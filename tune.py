#!/usr/bin/env python
"""Re-run the Optuna search of the CMPB notebooks on the new patient-level split.

Identical to the notebooks: TPE(seed=42), 20 trials, 10 epochs, patience 5, close_mosaic 3,
AdamW, imgsz 640, cache=disk, AMP, objective 0.5*mAP50-95 + 0.3*recall + 0.2*precision on the
validation split, same search space. Tuning uses the stock (flat) head; the best setting is then
used for every cell of the 2x2 ablation so the comparison is not confounded by tuning.

    python tune.py --model cfg/effb0_panet.yaml --data ~/icdas_patient_split/data.yaml --name effb0 --device 7
    -> tune/effb0/best_hyperparameters.json (+ optuna_trials_log.csv, optuna_study.db)
"""

import argparse
import json
import os
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="0")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batches", type=int, nargs="+", default=[16, 24, 32, 48, 64])
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    import optuna
    from ultralytics import YOLO

    d = Path("tune") / a.name
    d.mkdir(parents=True, exist_ok=True)
    log = d / "optuna_trials_log.csv"

    def objective(trial):
        p = dict(
            batch=trial.suggest_categorical("batch", a.batches),
            lr0=trial.suggest_float("lr0", 1e-4, 0.1, log=True),
            lrf=trial.suggest_float("lrf", 0.005, 0.2, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True),
            box=trial.suggest_float("box", 7.5, 25.0),
            cls=trial.suggest_float("cls", 0.3, 1.5),
            dfl=trial.suggest_float("dfl", 0.5, 4.0),
        )
        row = dict(trial=trial.number, **p)
        try:
            r = YOLO(a.model).train(
                data=a.data, imgsz=640, epochs=a.epochs, device=a.device, project=str(d.resolve()),
                name=f"trial_{trial.number:04d}", exist_ok=True, pretrained=False, optimizer="AdamW",
                patience=5, deterministic=True, cache="disk", verbose=False, plots=False, close_mosaic=3,
                amp=True, seed=0, workers=a.workers, **p,
            ).results_dict
            m, rc, pr = (r.get(k, 0.0) for k in ("metrics/mAP50-95(B)", "metrics/recall(B)", "metrics/precision(B)"))
            score = 0.5 * m + 0.3 * rc + 0.2 * pr
            row.update(map50=r.get("metrics/mAP50(B)", 0.0), map50_95=m, recall=rc, precision=pr, score=score, status="ok")
        except Exception as e:  # keep the study going, as in the notebooks
            score = 0.0
            row.update(score=0.0, status=f"failed: {str(e)[:120]}")
        pd.DataFrame([row]).to_csv(log, mode="a", header=not log.exists(), index=False)
        return score

    study = optuna.create_study(
        study_name=f"icdas_{a.name}", direction="maximize", sampler=optuna.samplers.TPESampler(seed=42),
        storage=f"sqlite:///{(d / 'optuna_study.db').resolve()}", load_if_exists=True,
    )
    done = len([t for t in study.trials if t.state.is_finished()])
    study.optimize(objective, n_trials=max(0, a.trials - done))
    json.dump(study.best_params, open(d / "best_hyperparameters.json", "w"), indent=4)
    print(f"best score {study.best_value:.5f} (trial {study.best_trial.number}) -> {d/'best_hyperparameters.json'}")
    print(json.dumps(study.best_params, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("ORD_HEAD", "flat")
    main()

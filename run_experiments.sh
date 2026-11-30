#!/usr/bin/env bash
# E1 + E2 + E3 on one B200: 2 variants x {flat, ordinal} x {hard, soft} x 3 seeds, then evaluation.
# Nano models use little memory, so several runs share the GPU (JOBS in parallel).
#
# EDIT THE PATHS BELOW, then:   bash run_experiments.sh
set -euo pipefail
export PATH="$HOME/venv-icdas/bin:$PATH"
export PATH="$HOME/venv-icdas/bin:$PATH"

DATA=$HOME/icdas_patient_split/data.yaml  # output of make_split.py
PATIENTS=$HOME/icdas_patient_split/patients.csv
EFFB0_YAML=cfg/effb0_panet.yaml          # EfficientNet-B0 + PANet (from the CMPB notebook)
RELAN_YAML=yolo12n.yaml                  # unmodified YOLOv12n (R-ELAN + PANet)
PREIMPORT=""                             # not needed: TorchVision backbones are built into Ultralytics
CONFUSION=""                             # 7x7 inter-rater confusion csv (optional, see README)
GPU=7                                    # GPU 7 is the free one on itdelb200b
JOBS=6                                   # parallel trainings on the same GPU
SEEDS="0 1 2"
SKIP_FLAT_HARD=0                         # 1 = reuse the CMPB checkpoints as the flat/hard cells

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p logs results

# ---- soft-label matrix (E2) -----------------------------------------------------------------
if [[ -n "$CONFUSION" ]]; then
  python label_matrix.py --confusion "$CONFUSION" --mix 0.5 -o label_matrix.npy
else
  python label_matrix.py --eps 0.1 --eps-pair 1,2:0.4 -o label_matrix.npy
fi

# ---- hyper-parameters: re-tuned on the new split with tune.py (run tune first) ---------------
for v in effb0 relan; do
  [[ -f tune/$v/best_hyperparameters.json ]] || { echo "missing tune/$v/best_hyperparameters.json - run tune.py first"; exit 1; }
done
declare -A HYP
HYP[effb0]="--model $EFFB0_YAML --hyp tune/effb0/best_hyperparameters.json"
HYP[relan]="--model $RELAN_YAML --hyp tune/relan/best_hyperparameters.json"

jobs_file=$(mktemp)
for v in effb0 relan; do
  for head in flat ordinal; do
    for lab in hard soft; do
      [[ "$SKIP_FLAT_HARD" == 1 && "$head" == flat && "$lab" == hard ]] && continue
      lm=""; [[ "$lab" == soft ]] && lm="--label-matrix label_matrix.npy"
      for s in $SEEDS; do
        name="${v}_${head}_${lab}_s${s}"
        [[ -f "runs/ordinal/$name/weights/best.pt" ]] && continue
        echo "python train.py ${HYP[$v]} --data $DATA --head $head $lm --seed $s --name $name --device $GPU ${PREIMPORT:+--preimport $PREIMPORT} > logs/$name.log 2>&1" >> "$jobs_file"
      done
    done
  done
done
echo "launching $(wc -l < "$jobs_file") trainings, $JOBS at a time"
xargs -P "$JOBS" -I{} bash -c "{}" < "$jobs_file"

# ---- evaluation (agreement + conformal) -----------------------------------------------------
for w in runs/ordinal/*/weights/best.pt; do
  name=$(basename "$(dirname "$(dirname "$w")")")
  [[ -f "results/$name/results.json" ]] && continue
  python evaluate.py --weights "$w" --data "$DATA" --split test --patient-map "$PATIENTS" \
    --device $GPU --out "results/$name" ${PREIMPORT:+--preimport $PREIMPORT} > "logs/eval_$name.log" 2>&1
done

# also standard Ultralytics mAP on the test split for every run
python summarize.py --results results --runs runs/ordinal --data "$DATA" --device $GPU ${PREIMPORT:+--preimport $PREIMPORT}

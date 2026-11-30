#!/usr/bin/env bash
# Train YOLOv8n, YOLO11n and RT-DETR-L (3 seeds each, flat head, hard labels) on the same
# patient-level split, then evaluate them exactly like the 24 earlier runs.
#
#   GPUS="5 7" nohup bash run_families.sh > logs/families.log 2>&1 &
#   DRY=1 bash run_families.sh            # only print what would be launched
#
# Finished runs (log contains "Results saved to") are skipped, so the script can be restarted.
set -uo pipefail
export PATH="$HOME/venv-icdas/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p logs results

DATA=$HOME/icdas_patient_split/data.yaml
PATIENTS=$HOME/icdas_patient_split/patients.csv
DENTALAI=${DENTALAI:-$HOME/dentalai}      # folder used earlier for external_dentalai.py
GPUS=(${GPUS:-5 7})
SLOTS=${SLOTS:-3}                          # parallel runs per GPU
DRY=${DRY:-0}

JOBS=()
for f in yolo11n yolov8n rtdetrl; do for s in 0 1 2; do JOBS+=("$f $s"); done; done

done_run() { grep -q "Results saved to" "logs/$1.log" 2>/dev/null; }
running()  { pgrep -f -- "--family $2 --seed $3 " >/dev/null; }

# distribute the jobs round-robin over the GPUs
declare -A Q
i=0
for j in "${JOBS[@]}"; do
  read -r f s <<< "$j"; n="${f}_flat_hard_s${s}"
  if done_run "$n" || running "$n" "$f" "$s"; then echo "skip $n"; continue; fi
  g=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  Q[$g]+="python train_family.py --family $f --seed $s --device $g > logs/$n.log 2>&1"$'\n'
done

for g in "${!Q[@]}"; do
  echo "[gpu $g]"; printf "%s" "${Q[$g]}" | sed 's/^/  /'
done
[[ $DRY == 1 ]] && exit 0

for g in "${!Q[@]}"; do
  printf "%s" "${Q[$g]}" | xargs -P "$SLOTS" -I{} bash -c "{}" &
done
wait
echo "== training finished $(date)"

G0=${GPUS[0]}
for f in yolo11n yolov8n rtdetrl; do for s in 0 1 2; do
  n="${f}_flat_hard_s${s}"
  done_run "$n" || { echo "not finished: $n"; continue; }
  [[ -f "results/$n/cache.npz" ]] && continue
  python evaluate.py --weights "runs/ordinal/$n/weights/best.pt" --data "$DATA" --split test \
    --patient-map "$PATIENTS" --device "$G0" --out "results/$n" > "logs/eval_$n.log" 2>&1 \
    && echo "evaluated $n" || echo "eval failed: $n (see logs/eval_$n.log)"
done; done

if [[ -f "$DENTALAI/data.yaml" ]]; then
  echo "== DentalAI inference $(date)"
  python external_dentalai.py infer --root "$DENTALAI" --runs runs/ordinal --out results_ext --device "$G0" \
    > logs/ext_families.log 2>&1 && echo "DentalAI done" || echo "DentalAI failed (see logs/ext_families.log)"
else
  echo "DentalAI not found at $DENTALAI (set DENTALAI=...); skipped"
fi
echo "== all done $(date)"

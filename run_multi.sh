#!/usr/bin/env bash
# Spread the 2x2x3 experiment over several GPUs without touching runs that are already going.
#   - a run is "done" when its log contains "Results saved to" (end of Ultralytics training)
#   - a run that is currently running is skipped
#   - each GPU has its own queue and number of parallel slots
# Afterwards: evaluation of every finished run + summary tables.
#
#   nohup bash run_multi.sh > logs/multi.log 2>&1 &
#   DRY=1 bash run_multi.sh      # only print what would be launched
set -uo pipefail
export PATH="$HOME/venv-icdas/bin:$PATH"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$(dirname "$0")"
mkdir -p logs results

DATA=$HOME/icdas_patient_split/data.yaml
PATIENTS=$HOME/icdas_patient_split/patients.csv
DRY=${DRY:-0}

# ---- queues: "gpu parallel_slots wait_for_gpu_to_be_free(0/1) : jobs (variant head labels seed)" ----
Q5_GPU=5; Q5_P=4; Q5_WAIT=0
Q5_JOBS=("effb0 ordinal hard 0" "effb0 ordinal hard 1" "effb0 ordinal hard 2"
         "effb0 ordinal soft 0" "effb0 ordinal soft 1" "effb0 ordinal soft 2")
Q7_GPU=7; Q7_P=6; Q7_WAIT=1   # GPU 7 first finishes the effb0 flat runs already going
Q7_JOBS=()
for h in flat ordinal; do for l in hard soft; do for s in 0 1 2; do Q7_JOBS+=("relan $h $l $s"); done; done; done

[[ -f label_matrix.npy ]] || python label_matrix.py --eps 0.1 --eps-pair 1,2:0.4 -o label_matrix.npy

done_run() { grep -q "Results saved to" "logs/$1.log" 2>/dev/null; }
running()  { pgrep -f -- "--name $1 " >/dev/null; }

job_cmd() {  # variant head labels seed gpu
  local v=$1 h=$2 l=$3 s=$4 g=$5
  local name="${v}_${h}_${l}_s${s}" model=cfg/effb0_panet.yaml lm=""
  [[ $v == relan ]] && model=yolo12n.yaml
  [[ $l == soft ]] && lm="--label-matrix label_matrix.npy"
  echo "python train.py --model $model --hyp tune/$v/best_hyperparameters.json --data $DATA --head $h $lm --seed $s --name $name --device $g > logs/$name.log 2>&1"
}

run_queue() {  # gpu slots wait jobs...
  local g=$1 p=$2 w=$3; shift 3
  local f; f=$(mktemp)
  local v h l s n
  for j in "$@"; do
    read -r v h l s <<< "$j"; n="${v}_${h}_${l}_s${s}"
    if done_run "$n" || running "$n"; then continue; fi
    job_cmd "$v" "$h" "$l" "$s" "$g" >> "$f"
  done
  echo "[gpu $g] $(wc -l < "$f") job(s), $p in parallel"
  if [[ $DRY == 1 ]]; then sed "s/^/  /" "$f"; return; fi
  if [[ $w == 1 ]]; then
    while pgrep -f -- "train.py .*--device $g\$" >/dev/null || pgrep -f -- "train.py .*--device $g " >/dev/null; do sleep 120; done
    echo "[gpu $g] free, starting $(date)"
  fi
  xargs -P "$p" -I{} bash -c "{}" < "$f"
  echo "[gpu $g] queue finished $(date)"
}

run_queue $Q5_GPU $Q5_P $Q5_WAIT "${Q5_JOBS[@]}" &
run_queue $Q7_GPU $Q7_P $Q7_WAIT "${Q7_JOBS[@]}" &
wait
[[ $DRY == 1 ]] && exit 0

# also wait for any run started before this script (e.g. by run_experiments.sh)
while pgrep -f "train.py --model" >/dev/null; do sleep 120; done

echo "== evaluation $(date)"
for d in runs/ordinal/*/; do
  name=$(basename "$d")
  done_run "$name" || { echo "skip $name (not finished)"; continue; }
  [[ -f "results/$name/results.json" ]] && continue
  python evaluate.py --weights "$d/weights/best.pt" --data "$DATA" --split test --patient-map "$PATIENTS" \
    --device $Q5_GPU --out "results/$name" > "logs/eval_$name.log" 2>&1 || echo "eval failed: $name"
done
python summarize.py --results results --runs runs/ordinal --data "$DATA" --device $Q5_GPU
echo "== all done $(date)"

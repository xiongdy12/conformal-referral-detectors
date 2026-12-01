# Confidence Is Not a Guarantee — code

Code for the paper **"Confidence Is Not a Guarantee: Conformal Referral Thresholds for Lightweight Object Detectors in Smartphone Dental Screening"** (Prasetyo et al., submitted to *SN Computer Science*).

The code trains lightweight detectors that grade tooth surfaces on the seven-level ICDAS caries scale, aggregates their detections into photograph- and patient-level referral scores, and calibrates referral thresholds with split-conformal and PAC (probably-approximately-correct) rules that guarantee a target sensitivity. It also contains the external tests on DentalAI and AlphaDent.

## Contents

| Path | Purpose |
|---|---|
| `ordinal_icdas/ordinal.py` | Ordinal (CORN) detection head, ordinal/soft-label loss and trainer for Ultralytics |
| `ordinal_icdas/conformal.py` | Conformal grade sets (marginal, ordinal, class-conditional), conformal and PAC referral thresholds, conformal risk control |
| `make_split.py` | Patient reconstruction and patient-level 70/20/10 split |
| `label_matrix.py` | Ordinal soft-label matrix |
| `tune.py` | Optuna hyper-parameter search |
| `train.py` | Train one YOLOv12 configuration (backbone x head x labels x seed) |
| `train_family.py` | Train YOLOv8n, YOLO11n or RT-DETR-L on the same split |
| `evaluate.py` | Test-set inference, agreement metrics, grade sets and referral analysis; writes `cache.npz` |
| `analysis_*.py` | Paper analyses from the caches (referral rules, patient level, per view, temperature scaling, calibration-set size, ensemble) |
| `external_dentalai.py`, `external_alphadent.py` | External tests (inference + analysis) |
| `make_figures.py`, `make_training_curves.py` | Figures |
| `run_multi.sh`, `run_families.sh` | Launch all runs |
| `cfg/` | Model definitions (EfficientNet-B0 / MobileNetV3 + PANet) |
| `tune/` | Selected hyper-parameters per backbone |

## Installation

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # Ultralytics 8.3.230, PyTorch with CUDA
```

## Data

* **Source dataset:** the photographs are public (Ahmed et al., Scientific Data 12:1297, 2025, CC BY 4.0). Our ICDAS re-annotation, patient mapping and split files (described in `DATA.md`) are available from the corresponding author (tegar.prasetyo@del.ac.id) on reasonable request. Place them in `~/icdas_patient_split` (`data.yaml`, `patients.csv`, `images/`, `labels/`).
* **DentalAI** (CC BY 4.0): Roboflow Universe, `pawan-valluri-detdk/dentalai-cpr8a`, exported in COCO-segmentation format.
* **AlphaDent** (CC BY 4.0): Zenodo, doi:10.5281/zenodo.16582489.

## Reproducing the paper

```bash
# 1. YOLOv12 configurations (8 configurations x 3 seeds) and their evaluation
bash run_multi.sh
# 2. YOLOv8n, YOLO11n and RT-DETR-L (3 seeds each)
GPUS="0 1 2" DENTALAI=~/dentalai bash run_families.sh
# 3. Analyses (CPU, from the caches)
python analysis_extra.py --results results --patients ~/icdas_patient_split/patients.csv --out results/extra
python analysis_patient.py results ~/icdas_patient_split/patients.csv results/extra
python analysis_view.py ...            # see the header of each script
python analysis_calsize_ensemble.py ...
# 4. External tests
python external_dentalai.py infer --root ~/dentalai --runs runs/ordinal && python external_dentalai.py analyse
python external_alphadent.py infer --root ~/alphadent --runs runs/ordinal && python external_alphadent.py analyse
```

The referral analysis only needs `results/<run>/cache.npz`, so every table can be recomputed without a GPU.

## Using a calibrated threshold at a new site

Collect at least 9 (conformal) or 22 (PAC) confirmed referral-grade patients, compute each patient's score (maximum of P(grade >= 5) over photographs and detections), and take the k-th smallest positive score as threshold (`ordinal_icdas/conformal.py`). See Algorithm 1 in the paper.

## Citation

See `CITATION.cff`. Please also cite the datasets you use.

## License

Code: MIT (see `LICENSE`).

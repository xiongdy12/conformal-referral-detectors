# ICDAS re-annotation and patient-level split of the Annotated Intraoral Image Dataset for Dental Caries Detection

This archive accompanies the paper **"Confidence Is Not a Guarantee: Conformal Referral Thresholds for Lightweight Object Detectors in Smartphone Dental Screening"** (Prasetyo et al.).

## Contents

* `images/{train,val,test}/` - 4,617 smartphone intraoral photographs (after removal of near-duplicates) from the public dataset of Ahmed et al. (Scientific Data 12:1297, 2025; CC BY 4.0).
* `labels/{train,val,test}/` - YOLO-format boxes with seven ICDAS classes (0 = D0 sound ... 6 = D6). Each visible surface was outlined in Roboflow and graded by a dentist on the study team; polygons were converted to enclosing boxes.
* `data.yaml` - Ultralytics data file.
* `patients.csv` - image-to-patient mapping (1,259 reconstructed patients) and photograph view.
* `split_table.csv` - patients, images and instances per class and split.

## Patient reconstruction

3,867 photographs carry a site-subject code (1,055 patients). The other 749 photographs were ordered by capture time and grouped into a new patient whenever the gap exceeded 180 s or a view would repeat (203 groups); one photograph forms its own group. The split is 70:20:10 by photographs, chosen among 3,000 patient permutations to match the overall class proportions.

## Licence and attribution

The photographs are redistributed under CC BY 4.0 from: Ahmed et al., "Annotated intraoral image dataset for dental caries detection", Scientific Data 12:1297 (2025). The ICDAS annotations, patient mapping and split files are released under CC BY 4.0. Please cite both the original dataset and our paper.

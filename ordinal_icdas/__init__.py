"""Ordinal + conformal ICDAS caries detection on top of Ultralytics YOLO."""

from .ordinal import (  # noqa: F401
    OrdinalDetect,
    OrdinalDetectionLoss,
    OrdinalDetectionModel,
    OrdinalTrainer,
    conditional_to_joint,
    is_ordinal,
    joint_to_cumulative,
    load_label_matrix,
    make_ordinal,
)

__version__ = "0.1.0"

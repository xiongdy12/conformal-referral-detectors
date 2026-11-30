"""Ordinal (CORN-style) detection head and losses for Ultralytics YOLO (tested on 8.3.230).

Design
------
The head keeps exactly ``nc`` class logits per anchor, so the network, the Ultralytics
validator, NMS and ONNX export are unchanged. Only the *meaning* of the logits changes:

    l_0            -> s_0 = P(object)                         (objectness, i.e. "a surface is here")
    l_j, j = 1..K-1 -> s_j = P(grade >= j | grade >= j-1, obj) (conditional ordinal steps, CORN)

Cumulative probabilities  P(grade >= j, obj) = prod_{i<=j} s_i  are monotone by construction,
and the head outputs the joint class probabilities

    p(k) = P(>=k) - P(>=k+1)      (sum_k p(k) = P(object))

so downstream code (mAP, NMS, the Android app) sees an ordinary ``nc``-class score vector.

Training modes (selected with environment variables so they survive DDP subprocesses):
    ORD_HEAD          = "ordinal" | "flat"        (default "flat" = stock Ultralytics head)
    ORD_LABEL_MATRIX  = path to a KxK .npy soft-label matrix Q (row k = target distribution
                        for an annotated grade k). Empty/unset = hard labels.

Combinations give a clean 2x2 ablation: {flat, ordinal} x {hard, soft}.
"""

from __future__ import annotations

import os
import numpy as np
import torch

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import v8DetectionLoss


# ----------------------------------------------------------------------------------------------
# probability transforms
# ----------------------------------------------------------------------------------------------
def conditional_to_joint(s: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Map conditional sigmoids s_j (along ``dim``) to joint class probabilities p(k).

    s: (..., K, ...) with s_0 = P(obj), s_j = P(>=j | >=j-1).
    returns p with the same shape, p(k) = P(>=k) * (1 - s_{k+1}), p(K-1) = P(>=K-1).
    """
    # explicit running product instead of torch.cumprod (not exportable to ONNX opset <= 17)
    parts = s.unbind(dim)
    cum = [parts[0]]
    for sj in parts[1:]:
        cum.append(cum[-1] * sj)  # P(>=j, obj)
    nxt = list(parts[1:]) + [torch.zeros_like(parts[0])]
    return torch.stack([c * (1.0 - n) for c, n in zip(cum, nxt)], dim)


def joint_to_cumulative(p: np.ndarray | torch.Tensor, axis: int = -1):
    """P(grade >= j, obj) from joint class probabilities (works for flat heads too)."""
    if isinstance(p, torch.Tensor):
        return torch.flip(torch.cumsum(torch.flip(p, [axis]), axis), [axis])
    return np.flip(np.cumsum(np.flip(p, axis), axis), axis)


# ----------------------------------------------------------------------------------------------
# head
# ----------------------------------------------------------------------------------------------
class OrdinalDetect(Detect):
    """Detect head whose class channels are CORN conditional logits (see module docstring)."""

    def _inference(self, x):
        y = super()._inference(x)  # (b, 4 + nc, a); class channels are sigmoid(logits) = s_j
        box, s = y.split((4, self.nc), 1)
        return torch.cat((box, conditional_to_joint(s, dim=1)), 1)

    def ordinal_bias_init(self, prior: np.ndarray | None = None):
        """Objectness keeps the Ultralytics prior; ordinal steps start at the class prior (or 0)."""
        for b in self.cv3:
            bias = b[-1].bias.data
            if prior is None:
                bias[1 : self.nc] = 0.0
            else:
                bias[1 : self.nc] = torch.as_tensor(prior, dtype=bias.dtype, device=bias.device)


def ordinal_step_prior(class_counts: np.ndarray) -> np.ndarray:
    """logit of P(>=j | >=j-1) for j = 1..K-1 from instance counts per grade."""
    c = np.asarray(class_counts, dtype=float) + 1.0
    tail = np.flip(np.cumsum(np.flip(c)))  # N(>=j)
    p = tail[1:] / tail[:-1]
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------------------------
# soft labels
# ----------------------------------------------------------------------------------------------
def load_label_matrix(path: str | None, nc: int) -> np.ndarray | None:
    if not path:
        return None
    Q = np.load(path).astype(np.float64)
    assert Q.shape == (nc, nc), f"label matrix must be {nc}x{nc}, got {Q.shape}"
    assert np.all(Q >= 0), "label matrix must be non-negative"
    return Q / Q.sum(1, keepdims=True)


# ----------------------------------------------------------------------------------------------
# losses
# ----------------------------------------------------------------------------------------------
class OrdinalDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss with (a) optional soft-label targets and (b) optional CORN ordinal cls loss.

    Box/DFL losses and the task-aligned assigner are untouched. For the ordinal head the assigner
    receives the *joint class probabilities* so that alignment is computed on p(gt grade).
    """

    def __init__(self, model, ordinal: bool, Q: np.ndarray | None, tal_topk: int = 10):
        super().__init__(model, tal_topk=tal_topk)
        self.ordinal = ordinal
        self.Q = None if Q is None else torch.tensor(Q, dtype=torch.float32, device=self.device)

    # --- helpers -------------------------------------------------------------------------------
    def _soft_dist(self, target_scores: torch.Tensor):
        """Return (w, q): alignment weight per anchor (b,a) and target grade distribution (b,a,K)."""
        w = target_scores.sum(-1)  # 0 for background
        k = target_scores.argmax(-1)
        if self.Q is not None:
            q = self.Q[k]
        else:
            q = torch.nn.functional.one_hot(k, self.nc).to(target_scores.dtype)
        return w, q

    def _cls_loss(self, logits: torch.Tensor, target_scores: torch.Tensor, fg_mask: torch.Tensor):
        dtype = logits.dtype
        if not self.ordinal:
            if self.Q is None:
                t = target_scores
            else:
                w, q = self._soft_dist(target_scores)
                t = w.unsqueeze(-1) * q * fg_mask.unsqueeze(-1)
            return self.bce(logits, t.to(dtype)).sum()

        # ordinal (CORN): objectness on every anchor, conditional steps on foreground anchors
        w, q = self._soft_dist(target_scores)
        w = w * fg_mask
        loss_obj = self.bce(logits[..., 0], w.to(dtype)).sum()
        if not fg_mask.any():
            return loss_obj
        lf, wf, qf = logits[fg_mask], w[fg_mask], q[fg_mask].float()  # (n,K)
        tail = torch.flip(torch.cumsum(torch.flip(qf, [1]), 1), [1])  # q(>=j), tail[:,0] = 1
        reach = tail[:, :-1]  # weight of step j: P(>= j-1)
        t = torch.where(reach > 0, tail[:, 1:] / reach.clamp_min(1e-12), torch.zeros_like(reach))
        step = self.bce(lf[:, 1:], t.to(dtype)) * reach.to(dtype)  # (n, K-1)
        loss_ord = (step.sum(1) * wf.to(dtype)).sum()
        return loss_obj + loss_ord

    # --- main ----------------------------------------------------------------------------------
    def __call__(self, preds, batch):
        from ultralytics.utils.tal import make_anchors

        loss = torch.zeros(3, device=self.device)
        feats = preds[1] if isinstance(preds, tuple) else preds
        pred_distri, pred_scores = torch.cat([xi.view(feats[0].shape[0], self.no, -1) for xi in feats], 2).split(
            (self.reg_max * 4, self.nc), 1
        )
        pred_scores = pred_scores.permute(0, 2, 1).contiguous()
        pred_distri = pred_distri.permute(0, 2, 1).contiguous()

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(feats[0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]
        anchor_points, stride_tensor = make_anchors(feats, self.stride, 0.5)

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        probs = pred_scores.detach().sigmoid()
        if self.ordinal:
            probs = conditional_to_joint(probs, dim=-1)
        _, target_bboxes, target_scores, fg_mask, _ = self.assigner(
            probs,
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )
        target_scores_sum = max(target_scores.sum(), 1)

        loss[1] = self._cls_loss(pred_scores, target_scores, fg_mask) / target_scores_sum

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor,
                target_scores, target_scores_sum, fg_mask,
            )
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return loss * batch_size, loss.detach()


# ----------------------------------------------------------------------------------------------
# model / trainer glue
# ----------------------------------------------------------------------------------------------
class OrdinalDetectionModel(DetectionModel):
    """DetectionModel whose criterion honours ``self.ord_mode`` / ``self.ord_Q`` (pickled with the ckpt)."""

    def init_criterion(self):
        return OrdinalDetectionLoss(
            self, ordinal=getattr(self, "ord_mode", "flat") == "ordinal", Q=getattr(self, "ord_Q", None)
        )


def make_ordinal(model: DetectionModel, mode: str, Q: np.ndarray | None, prior: np.ndarray | None = None):
    """Convert a freshly built Ultralytics DetectionModel in place. Call *before* loading weights."""
    assert mode in ("flat", "ordinal"), mode
    model.__class__ = OrdinalDetectionModel
    model.ord_mode = mode
    model.ord_Q = Q
    head = model.model[-1]
    assert isinstance(head, Detect) and not getattr(head, "end2end", False), "needs a standard Detect head"
    if mode == "ordinal":
        head.__class__ = OrdinalDetect
        head.ordinal_bias_init(prior)
    return model


def is_ordinal(model) -> bool:
    return isinstance(model.model[-1], OrdinalDetect)


class OrdinalTrainer(DetectionTrainer):
    """DetectionTrainer that builds an OrdinalDetectionModel according to ORD_* env vars."""

    def get_model(self, cfg=None, weights=None, verbose=True):
        from ultralytics.utils import RANK

        mode = os.environ.get("ORD_HEAD", "flat").lower()
        Q = load_label_matrix(os.environ.get("ORD_LABEL_MATRIX", ""), self.data["nc"])
        prior = None
        if mode == "ordinal" and os.environ.get("ORD_PRIOR_INIT", "1") == "1":
            try:
                prior = ordinal_step_prior(self._class_counts())
            except Exception as e:  # pragma: no cover
                LOGGER.warning(f"ordinal prior init skipped: {e}")
        model = DetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        make_ordinal(model, mode, Q, prior)
        if weights:
            model.load(weights)
        LOGGER.info(f"[ordinal_icdas] head={mode} soft_labels={'yes' if Q is not None else 'no'} prior={prior}")
        return model

    def _class_counts(self) -> np.ndarray:
        import glob

        from ultralytics.data.utils import img2label_paths

        train = self.data["train"]
        files = []
        for t in train if isinstance(train, list) else [train]:
            t = str(t)
            if os.path.isdir(t):
                files += sorted(glob.glob(os.path.join(t, "**", "*.*"), recursive=True))
            elif t.endswith(".txt"):
                files += [ln.strip() for ln in open(t) if ln.strip()]
        counts = np.zeros(self.data["nc"])
        for lp in img2label_paths(files):
            if os.path.isfile(lp):
                for ln in open(lp):
                    if ln.strip():
                        counts[int(float(ln.split()[0]))] += 1
        if counts.sum() == 0:
            raise RuntimeError("no labels found")
        return counts


__all__ = [
    "OrdinalDetect",
    "OrdinalDetectionLoss",
    "OrdinalDetectionModel",
    "OrdinalTrainer",
    "conditional_to_joint",
    "joint_to_cumulative",
    "make_ordinal",
    "is_ordinal",
    "load_label_matrix",
    "ordinal_step_prior",
]

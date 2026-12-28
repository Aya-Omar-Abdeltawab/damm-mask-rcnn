"""Mask R-CNN set up like the paper: LVIS weights and Detectron2 conventions.

The settings come from the paper and from the authors' published
DAMM_config.yaml. Detectron2 itself is not needed.
"""
import pickle

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection import roi_heads as tv_roi_heads
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.rpn import RegionProposalNetwork

from .model import NUM_CLASSES, AlignedRoIPool, convert_detectron2_state

TRAIN_SIZES = (640, 672, 704, 736, 768, 800)


class _ArraysOnly(pickle.Unpickler):
    """Refuses everything except numpy arrays, so the file cannot run code."""
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
               ("numpy", "dtype"), ("collections", "OrderedDict"), ("_codecs", "encode"),
               ("numpy.core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"not allowed: {module}.{name}")
        return super().find_class(module, name)


def l1_box_loss(logits, deltas, labels, targets):
    """Fast R-CNN loss with plain L1 (Detectron2 SMOOTH_L1_BETA = 0)."""
    labels, targets = torch.cat(labels), torch.cat(targets)
    positive = torch.where(labels > 0)[0]
    deltas = deltas.reshape(len(labels), -1, 4)[positive, labels[positive]]
    box = F.l1_loss(deltas, targets[positive], reduction="sum") / labels.numel()
    return F.cross_entropy(logits, labels), box


class L1RoIHeads(tv_roi_heads.RoIHeads):
    def forward(self, *args, **kwargs):
        original = tv_roi_heads.fastrcnn_loss
        tv_roi_heads.fastrcnn_loss = l1_box_loss
        try:
            return super().forward(*args, **kwargs)
        finally:
            tv_roi_heads.fastrcnn_loss = original


class L1RPN(RegionProposalNetwork):
    def compute_loss(self, objectness, deltas, labels, targets):
        pos, neg = self.fg_bg_sampler(labels)
        pos, neg = torch.where(torch.cat(pos))[0], torch.where(torch.cat(neg))[0]
        picked = torch.cat([pos, neg])
        labels, targets = torch.cat(labels), torch.cat(targets)
        box = F.l1_loss(deltas[pos], targets[pos], reduction="sum") / picked.numel()
        score = F.binary_cross_entropy_with_logits(objectness.flatten()[picked], labels[picked])
        return score, box


def build_paper_model(lvis_weights=None):
    # Frozen batch norm; the stem and the first stage are not trained (FREEZE_AT: 2).
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3)
    for layer in (backbone.body.layer2, backbone.body.layer3, backbone.body.layer4):
        layer[0].conv1.stride, layer[0].conv2.stride = (2, 2), (1, 1)  # STRIDE_IN_1X1
    model = MaskRCNN(backbone, NUM_CLASSES, min_size=TRAIN_SIZES, max_size=1333,
                     image_mean=[123.675 / 255, 116.28 / 255, 103.53 / 255],
                     image_std=[1 / 255] * 3, rpn_post_nms_top_n_train=1000)
    model.roi_heads.box_roi_pool = AlignedRoIPool(output_size=7)
    model.roi_heads.mask_roi_pool = AlignedRoIPool(output_size=14)
    model.rpn.__class__, model.roi_heads.__class__ = L1RPN, L1RoIHeads
    ratios = torch.tensor([0.5, 1.0, 2.0])
    cells = []
    for size in (32, 64, 128, 256, 512):  # Detectron2 does not round its base anchors
        w = torch.sqrt(size ** 2 / ratios)
        h = w * ratios
        cells.append(torch.stack([-w, -h, w, h], dim=1) / 2)
    model.rpn.anchor_generator.cell_anchors = cells
    box, mask = model.roi_heads.box_predictor, model.roi_heads.mask_predictor
    for layer, std in ((box.cls_score, 0.01), (box.bbox_pred, 0.001), (mask.mask_fcn_logits, 0.001)):
        nn.init.normal_(layer.weight, std=std)
        nn.init.zeros_(layer.bias)
    if lvis_weights:
        load_lvis(model, lvis_weights)
    return model


def load_lvis(model, path):
    """Load Detectron2's LVIS v0.5 Mask R-CNN R50-FPN, except its class-specific layers."""
    with open(path, "rb") as f:
        raw = _ArraysOnly(f, encoding="latin1").load()["model"]
    raw = {k: torch.as_tensor(v) for k, v in raw.items()
           if ".box_predictor." not in k and "mask_head.predictor" not in k}
    state = convert_detectron2_state(raw)
    for name, value in raw.items():
        if name.startswith("roi_heads.mask_head."):
            _, _, module, kind = name.split(".")
            if module == "deconv":
                state[f"roi_heads.mask_predictor.conv5_mask.{kind}"] = value
            else:
                state[f"roi_heads.mask_head.{int(module[-1]) - 1}.0.{kind}"] = value
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed = ("roi_heads.box_predictor.", "roi_heads.mask_predictor.mask_fcn_logits.")
    wrong = [k for k in missing if not k.startswith(allowed)]
    if wrong or unexpected:
        raise RuntimeError(f"LVIS weights do not match: missing {wrong}, unexpected {unexpected}")


def load_paper_model(path):
    model = build_paper_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model

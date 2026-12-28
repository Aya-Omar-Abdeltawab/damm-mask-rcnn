"""Mask R-CNN / Faster R-CNN with a ResNet-50 FPN backbone, in plain torchvision.

Two models are available:

* `build_mask_rcnn`  - Mask R-CNN, one foreground class ("mouse").
* `load_released_damm` - the authors' released checkpoint. It was trained with
  Detectron2 and has `MASK_ON: false`, so it is a box-only Faster R-CNN. We port
  the weights and reproduce the Detectron2 conventions that differ from
  torchvision, so Detectron2 itself is not needed.
"""
import torch
from torch import nn
from torchvision.models import ResNet50_Weights
from torchvision.models.detection import (MaskRCNN_ResNet50_FPN_Weights,
                                          fasterrcnn_resnet50_fpn,
                                          maskrcnn_resnet50_fpn)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import roi_align

NUM_CLASSES = 2  # background + mouse


def build_mask_rcnn(pretrained="coco", min_size=800, max_size=1333):
    """Mask R-CNN whose box and mask predictors are replaced for one class."""
    weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1 if pretrained == "coco" else None
    backbone = ResNet50_Weights.IMAGENET1K_V1 if pretrained == "imagenet" else None
    model = maskrcnn_resnet50_fpn(weights=weights, weights_backbone=backbone,
                                  min_size=min_size, max_size=max_size)
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(
        heads.box_predictor.cls_score.in_features, NUM_CLASSES)
    heads.mask_predictor = MaskRCNNPredictor(
        heads.mask_predictor.conv5_mask.in_channels, 256, NUM_CLASSES)
    return model


def load_mask_rcnn(path, **kwargs):
    model = build_mask_rcnn(pretrained=None, **kwargs)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


class AlignedRoIPool(nn.Module):
    """FPN RoIAlign with the half-pixel correction (Detectron2 ROIAlignV2)."""

    def __init__(self, names=("0", "1", "2", "3"), output_size=7):
        super().__init__()
        self.names, self.output_size = names, (output_size, output_size)

    def forward(self, features, boxes, image_shapes):
        ids = torch.cat([b.new_full((len(b), 1), i) for i, b in enumerate(boxes)])
        rois = torch.cat([ids, torch.cat(boxes)], dim=1)
        area = (rois[:, 3] - rois[:, 1]) * (rois[:, 4] - rois[:, 2])
        level = torch.floor(4 + torch.log2(area.clamp(min=0).sqrt() / 224 + 1e-8))
        level = level.clamp(2, 5) - 2
        first = features[self.names[0]]
        out = first.new_zeros((len(rois), first.shape[1], *self.output_size))
        for i, name in enumerate(self.names):
            idx = torch.where(level == i)[0]
            if len(idx):
                pooled = roi_align(features[name], rois[idx], self.output_size,
                                   spatial_scale=1 / 2 ** (i + 2),
                                   sampling_ratio=0, aligned=True)
                out[idx] = pooled.to(out.dtype)
        return out


def _convert_backbone_name(name):
    """backbone.bottom_up.res3.0.conv1.norm.weight -> backbone.body.layer2.0.bn1.weight"""
    name = name.replace("backbone.bottom_up.", "backbone.body.")
    name = name.replace("stem.conv1.norm.", "bn1.").replace("stem.conv1.", "conv1.")
    for i in range(2, 6):
        name = name.replace(f"res{i}.", f"layer{i - 1}.")
    for i in range(1, 4):
        name = name.replace(f"conv{i}.norm.", f"bn{i}.")
    return name.replace("shortcut.norm.", "downsample.1.").replace("shortcut.", "downsample.0.")


def convert_detectron2_state(state):
    """Rename Detectron2 Faster R-CNN weights and reorder them for torchvision."""
    out = {}
    for name, value in state.items():
        if name.startswith("backbone.bottom_up."):
            out[_convert_backbone_name(name)] = value
        elif name.startswith("backbone.fpn_"):
            _, module, kind = name.split(".")
            block = "inner" if "lateral" in module else "layer"
            out[f"backbone.fpn.{block}_blocks.{int(module[-1]) - 2}.0.{kind}"] = value
        elif name.startswith("proposal_generator.rpn_head."):
            _, _, module, kind = name.split(".")
            target = {"conv": "conv.0.0", "objectness_logits": "cls_logits",
                      "anchor_deltas": "bbox_pred"}[module]
            out[f"rpn.head.{target}.{kind}"] = value
        elif name.startswith("roi_heads.box_head."):
            _, _, module, kind = name.split(".")
            out[f"roi_heads.box_head.fc{int(module[-1]) + 5}.{kind}"] = value
        elif name.startswith("roi_heads.box_predictor.cls_score."):
            # Detectron2 stores the background class last, torchvision first.
            out[name] = torch.cat([value[-1:], value[:-1]])
        elif name.startswith("roi_heads.box_predictor.bbox_pred."):
            # torchvision also keeps (unused) box deltas for the background.
            out[name] = torch.cat([torch.zeros_like(value[:4]), value])
    # The network was trained on BGR images; flip the first filters to take RGB.
    out["backbone.body.conv1.weight"] = out["backbone.body.conv1.weight"].flip(1)
    return out


def load_released_damm(path, min_size=800, max_size=1333):
    """Load the authors' DAMM_weights.pth into a torchvision Faster R-CNN."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = convert_detectron2_state(state.get("model", state))
    model = fasterrcnn_resnet50_fpn(
        weights=None, weights_backbone=None, num_classes=NUM_CLASSES,
        min_size=min_size, max_size=max_size,
        image_mean=[123.675 / 255, 116.28 / 255, 103.53 / 255],
        image_std=[1 / 255] * 3)  # Detectron2 only subtracts the mean (0-255 range)
    model.roi_heads.box_roi_pool = AlignedRoIPool()
    for layer in (model.backbone.body.layer2, model.backbone.body.layer3,
                  model.backbone.body.layer4):
        layer[0].conv1.stride, layer[0].conv2.stride = (2, 2), (1, 1)  # STRIDE_IN_1X1
    # torchvision rounds its base anchors, Detectron2 does not.
    ratios = torch.tensor([0.5, 1.0, 2.0])
    cells = []
    for size in (32, 64, 128, 256, 512):
        w = torch.sqrt(size ** 2 / ratios)
        h = w * ratios
        cells.append(torch.stack([-w, -h, w, h], dim=1) / 2)
    model.rpn.anchor_generator.cell_anchors = cells
    model.load_state_dict(state, strict=True)
    return model


def half_precision(state):
    """Store weights as 16-bit floats, except tensors with values too large for them.

    Detectron2 models work on 0-255 images, so the first running variance exceeds
    65504 and would silently become infinite.
    """
    out = {}
    for name, value in state.items():
        small = value.half() if value.is_floating_point() else value
        out[name] = small if torch.isfinite(small).all() else value
    return out


def load_model(path, kind="mask", **kwargs):
    if kind == "paper":
        from .paper import load_paper_model
        return load_paper_model(path)
    return load_released_damm(path, **kwargs) if kind == "released" else load_mask_rcnn(path, **kwargs)

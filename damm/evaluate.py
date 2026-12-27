"""COCO-style average precision for boxes and masks."""
import contextlib
import io

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from .data import MouseDataset, batches


def ground_truth(records):
    images, annotations = [], []
    for i, r in enumerate(records):
        images.append({"id": i, "height": r["height"], "width": r["width"]})
        for (x1, y1, x2, y2), rle in zip(r["boxes"], r["rles"]):
            ann = {"id": len(annotations) + 1, "image_id": i, "category_id": 1, "iscrowd": 0,
                   "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)}
            if rle is not None:
                ann["segmentation"] = rle
                ann["area"] = float(mask_utils.area(rle))
            annotations.append(ann)
    coco = COCO()
    coco.dataset = {"info": {}, "images": images, "annotations": annotations,
                    "categories": [{"id": 1, "name": "mouse"}]}
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
    return coco


@torch.inference_mode()
def predict(model, records, device, workers=4):
    """Run the detector and return COCO-format results."""
    model.eval().to(device)
    results = []
    for images, targets in batches(MouseDataset(records), ([i] for i in range(len(records))), workers):
        i = targets[0]["image_id"]
        r = records[i]
        h, w = images[0].shape[-2:]
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model([images[0].to(device)])[0]
        boxes = out["boxes"].float().cpu().numpy() * np.array([r["width"] / w, r["height"] / h] * 2)
        masks = (out["masks"][:, 0] > 0.5).cpu().numpy() if "masks" in out else None
        if masks is not None and (h, w) != (r["height"], r["width"]):
            raise ValueError(f"image size differs from its annotation: {r['path']}")
        for k, score in enumerate(out["scores"].float().cpu().tolist()):
            x1, y1, x2, y2 = boxes[k].tolist()
            item = {"image_id": i, "category_id": 1, "score": score,
                    "bbox": [x1, y1, x2 - x1, y2 - y1]}
            if masks is not None:
                item["segmentation"] = mask_utils.encode(np.asfortranarray(masks[k].astype(np.uint8)))
            results.append(item)
    return results


def average_precision(records, results):
    """AP, AP50 and AP75 in percent, for boxes and (if predicted) masks."""
    kinds = ["bbox"] + (["segm"] if results and "segmentation" in results[0] else [])
    metrics = {}
    for kind in kinds:
        if not results:
            metrics.update({f"{kind}_{m}": 0.0 for m in ("AP", "AP50", "AP75")})
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            gt = ground_truth(records)
            dt = gt.loadRes([dict(x) for x in results])
            ev = COCOeval(gt, dt, kind)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        for name, value in zip(("AP", "AP50", "AP75"), ev.stats[:3]):
            metrics[f"{kind}_{name}"] = round(float(value) * 100, 2)
    return metrics


def evaluate(model, records, device, workers=4):
    return average_precision(records, predict(model, records, device, workers))

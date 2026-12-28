"""Reading the DAMM datasets (one metadata.json per experimental setup)."""
import json
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools import mask as mask_utils
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

# Folder names are spelled exactly as in the released archive.
LES = [f"lab_exparamental_setups/{n}" for n in
       ("perfect_setup", "black_multi_mice", "colorful_multi_mice", "playground",
        "light_dark_nest")]
PAES = [f"publically_available_setups/{n}" for n in
        ("golden_open_feild", "golden_home_cage_greyscale", "golden_home_cage_color",
         "mars_multi", "trimice_dlc", "pennington_maze", "mcdannald_rat_operant_chamber")]
CHALLENGE = [f"challenge_setups/{cage}_{coat}_{camera}"
             for cage in ("top", "ratcage", "grate")
             for coat in ("white", "black", "brown")
             for camera in ("DSLR", "actioncam")]
PRETRAIN = "AER_pretraining_set"


def polygons_to_rle(polygons, height, width):
    polygons = [p for p in polygons if len(p) >= 6]
    if not polygons:
        return None
    return mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))


def find_image(folder, file_name):
    """File names in the metadata may carry extra leading folders."""
    parts = Path(file_name).parts
    for i in range(len(parts)):
        path = folder.joinpath(*parts[i:])
        if path.is_file():
            return path
    return None


def load_records(folder):
    """Return a list of {path, height, width, boxes, rles} for one setup."""
    folder = Path(folder)
    raw = json.loads((folder / "metadata.json").read_text())
    raw = raw["annotations"] if isinstance(raw, dict) else raw
    records, seen = [], set()
    for item in sorted(raw, key=lambda r: r["file_name"]):
        path = find_image(folder, item["file_name"])
        # Skip missing files and repeated entries (a repeat could put the same
        # image in both the training and the test split).
        if path is None or path in seen:
            continue
        seen.add(path)
        h, w = int(item["height"]), int(item["width"])
        boxes, rles = [], []
        for ann in item["annotations"]:
            x1, y1, x2, y2 = np.asarray(ann["bbox"], dtype=float).reshape(-1)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            boxes.append([x1, y1, x2, y2])
            rles.append(polygons_to_rle(ann.get("segmentation") or [], h, w))
        records.append({"path": str(path), "height": h, "width": w,
                        "boxes": boxes, "rles": rles})
    return records


def few_shot_split(records, shots, seed, test_size=50):
    """Random split: 50 test images, then the first `shots` remaining images.

    For one seed the test set is the same for every number of shots.
    """
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    test = [records[i] for i in order[:test_size]]
    train = [records[i] for i in order[test_size:test_size + shots]]
    return train, test


def read_image(path):
    # imdecode instead of imread: imread fails on non-ASCII Windows paths.
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def to_tensor(image):
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255


class MouseDataset(Dataset):
    """Images and targets in the format expected by torchvision detectors."""

    def __init__(self, records, train=False, max_side=1333, cache=False, jitter=True):
        self.records, self.train, self.max_side = records, train, max_side
        self.cache = {} if cache else None  # keep decoded images of small datasets
        self.jitter = ColorJitter(0.2, 0.2, 0.2, 0.02) if jitter else (lambda image: image)

    def __len__(self):
        return len(self.records)

    def load_training_item(self, index):
        """Decode one image with its boxes and masks, limited to `max_side` pixels."""
        if self.cache is not None and index in self.cache:
            return self.cache[index]
        r = self.records[index]
        image = read_image(r["path"])
        h, w = image.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        size = (round(w * scale), round(h * scale))
        # Annotations refer to the metadata size, which can differ from the file.
        boxes = torch.tensor(r["boxes"], dtype=torch.float32).reshape(-1, 4)
        boxes = boxes * torch.tensor([size[0] / r["width"], size[1] / r["height"]] * 2)
        if size != (w, h):
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        masks = np.zeros((len(boxes), size[1], size[0]), np.uint8)
        for i, rle in enumerate(r["rles"]):
            if rle is not None:
                masks[i] = cv2.resize(mask_utils.decode(rle), size, interpolation=cv2.INTER_NEAREST)
        if self.cache is not None:
            self.cache[index] = (image, boxes, masks)
        return image, boxes, masks

    def __getitem__(self, index):
        if not self.train:
            return to_tensor(read_image(self.records[index]["path"])), {"image_id": index}
        image, boxes, masks = self.load_training_item(index)
        if random.random() < 0.5:
            width = image.shape[1]
            image, masks = image[:, ::-1], masks[:, :, ::-1]
            boxes = torch.stack([width - boxes[:, 2], boxes[:, 1],
                                 width - boxes[:, 0], boxes[:, 3]], dim=1)
        target = {"boxes": boxes.clone(), "labels": torch.ones(len(boxes), dtype=torch.int64),
                  "masks": torch.from_numpy(masks.copy())}
        return self.jitter(to_tensor(image)), target


def batches(dataset, index_batches, threads=4):
    """Yield (images, targets), loading ahead with threads.

    Threads are used instead of DataLoader workers because few-shot runs are short
    and starting worker processes on Windows takes longer than the training itself.
    """
    load = lambda indices: tuple(zip(*(dataset[i] for i in indices)))
    index_batches = iter(index_batches)
    with ThreadPoolExecutor(max(1, threads)) as pool:
        queue = deque(pool.submit(load, b) for b in islice(index_batches, 2 * max(1, threads)))
        while queue:
            yield queue.popleft().result()
            for b in islice(index_batches, 1):
                queue.append(pool.submit(load, b))

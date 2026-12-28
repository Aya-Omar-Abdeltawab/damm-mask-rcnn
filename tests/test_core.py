import numpy as np
import pytest
import torch

from damm.data import few_shot_split, load_records, MouseDataset
from damm.evaluate import average_precision
from damm.model import AlignedRoIPool, build_mask_rcnn
from damm.sort import (Sort, iou_matrix, multi_object_accuracy, single_object_accuracy)


@pytest.fixture
def setup_folder(tmp_path):
    import cv2
    import json
    (tmp_path / "images").mkdir()
    items = []
    for i in range(4):
        cv2.imwrite(str(tmp_path / "images" / f"{i}.png"), np.full((100, 120, 3), 200, np.uint8))
        items.append({"file_name": f"lab/images/{i}.png", "height": 100, "width": 120, "image_id": i,
                      "annotations": [{"bbox": [[10, 20], [50, 60]], "category_id": 0,
                                       "segmentation": [[10, 20, 50, 20, 50, 60, 10, 60]]}]})
    (tmp_path / "metadata.json").write_text(json.dumps({"annotations": items}))
    return tmp_path


def test_records_and_dataset(setup_folder):
    records = load_records(setup_folder)
    assert len(records) == 4
    image, target = MouseDataset(records, train=True)[0]
    assert image.shape == (3, 100, 120)
    x1, y1, x2, y2 = target["boxes"][0].int().tolist()
    mask = target["masks"][0]
    # Box and mask must stay aligned after the random flip.
    assert mask[y1 + 1:y2 - 1, x1 + 1:x2 - 1].all() and mask.sum() == pytest.approx(1600, rel=0.06)


def test_split_is_disjoint_and_shares_test_images():
    records = list(range(100))
    train20, test20 = few_shot_split(records, 20, seed=1)
    train50, test50 = few_shot_split(records, 50, seed=1)
    assert test20 == test50 and len(test20) == 50
    assert not set(train50) & set(test50) and train50[:20] == train20


def test_perfect_and_missing_predictions(setup_folder):
    records = load_records(setup_folder)
    results = [{"image_id": i, "category_id": 1, "score": 0.9, "bbox": [10, 20, 40, 40],
                "segmentation": r["rles"][0]} for i, r in enumerate(records)]
    perfect = average_precision(records, results)
    assert perfect["bbox_AP75"] == 100 and perfect["segm_AP75"] == 100
    assert 45 < average_precision(records, results[:2])["segm_AP75"] < 55
    assert average_precision(records, [])["bbox_AP75"] == 0


def test_mask_rcnn_forward():
    model = build_mask_rcnn(pretrained=None, min_size=128, max_size=160).eval()
    with torch.inference_mode():
        out = model([torch.rand(3, 100, 120)])[0]
    assert set(out) == {"boxes", "labels", "scores", "masks"}


def test_aligned_pool_reads_the_centre():
    # On a horizontal ramp the pooled value equals the RoI's centre coordinate.
    ramp = (torch.arange(64.) + 0.5).expand(1, 1, 64, 64)
    features = {str(i): ramp for i in range(4)}
    out = AlignedRoIPool(output_size=7)(features, [torch.tensor([[40., 40., 80., 80.]])], None)
    assert out[0, 0, 3, 3].item() == pytest.approx(60 / 4, abs=1e-4)


def test_iou():
    assert iou_matrix([[0, 0, 10, 10]], [[5, 0, 15, 10]])[0, 0] == pytest.approx(1 / 3)


def test_sort_keeps_identities_through_a_gap():
    tracker, ids = Sort(max_age=10, min_hits=1), []
    for t in range(30):
        boxes = [[t * 3, 10, t * 3 + 20, 30], [200 - t * 3, 60, 220 - t * 3, 80]]
        if 12 <= t < 16:
            boxes = boxes[:1]
        ids.append({round(b[1] / 50): i for i, b in tracker.update(boxes)})
    assert ids[-1] == ids[5] and len(ids[-1]) == 2


def test_tracking_metrics():
    truth = {f: [(1, [0, 0, 10, 10]), (2, [50, 50, 60, 60])] for f in range(10)}
    same = {f: [(7, [0, 0, 10, 10]), (8, [50, 50, 60, 60])] for f in range(10)}
    assert multi_object_accuracy(truth, same)["MOTA"] == 100
    swapped = {f: v if f < 5 else [(8, v[0][1]), (7, v[1][1])] for f, v in same.items()}
    assert multi_object_accuracy(truth, swapped)["id_switches"] == 2
    one = {f: v[:1] for f, v in truth.items()}
    assert single_object_accuracy(one, {f: same[f] for f in range(5)}) == 50


def test_paper_model_trains_with_accumulation_and_resumes(setup_folder, tmp_path):
    from damm.paper import build_paper_model
    from damm.train import set_seed, train
    set_seed(0)
    model = build_paper_model()
    model.transform.min_size, model.transform.max_size = (96, 128), 160
    frozen = model.backbone.body.conv1.weight.clone()
    records, device = load_records(setup_folder), torch.device("cpu")
    options = dict(batch_size=2, micro_batch=1, workers=1, paper=True, log_every=1)
    history = []
    train(model, records, device, 2, history=history, **options)
    assert [h["step"] for h in history] == [1, 2]
    assert torch.equal(frozen, model.backbone.body.conv1.weight)
    out = model.eval()([torch.rand(3, 100, 120)])[0]
    assert set(out) == {"boxes", "labels", "scores", "masks"}


def test_checkpoint_continues(setup_folder, tmp_path):
    from damm.train import train
    file, history = tmp_path / "run.ckpt", []
    model = torch.nn.Linear(1, 1)
    model.forward = lambda images, targets: {"l": (model.weight ** 2).sum()}
    records, device = load_records(setup_folder), torch.device("cpu")
    train(model, records, device, 500, 1, warmup=100, log_every=250, history=history, checkpoint=file)
    again = []
    train(model, records, device, 750, 1, warmup=100, log_every=250, history=again, checkpoint=file)
    assert [h["step"] for h in again] == [250, 500, 750]
    assert again[-1]["lr"] == pytest.approx(0.005)


def test_half_precision_keeps_large_values():
    from damm.model import half_precision
    state = {"big": torch.tensor([83614.7]), "small": torch.tensor([0.5]), "n": torch.tensor([3])}
    out = half_precision(state)
    assert out["big"].item() == state["big"].item()
    assert out["small"].dtype == torch.float16 and out["n"].dtype == torch.int64

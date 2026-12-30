"""Fine-tune one model for all places shown in the demo.

The single-place models (finetune_demo.py, finetune_video.py) forget other places.
Here the model sees 20 images of each of the six sample setups and 50 frames of the
infrared video, mixed with images of the original training set so that it keeps what
it knew. Mixing in old images is our addition and is not part of the paper.

Not used for training: the sample images of the demo, the 50 test images of every
setup, and the first half of the video.
"""
import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import cv2
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from damm.data import LES, PRETRAIN, few_shot_split, load_records, polygons_to_rle
from damm.evaluate import evaluate
from damm.model import half_precision, load_model
from damm.sort import multi_object_accuracy
from damm.train import set_seed, train
from track import read_truth, track_video

# Setup and the position of the demo's sample image in it.
SETUPS = {LES[0]: 3, LES[1]: 10, LES[2]: 20, LES[4]: 15,
          "challenge_setups/top_white_DSLR": 5, "challenge_setups/grate_brown_DSLR": 8}
VIDEO = Path("multi_animal_tracking/multi_ir_lighting")


def video_records(folder, target, shots, seed):
    """Save `shots` random frames of the second half and return them as records."""
    frames = json.loads((folder / "metadata.json").read_text())["annotations"]
    labels = {int(f["frame_id"]): f["annotations"] for f in frames}
    half = (max(labels) + 1) // 2
    chosen = set(random.Random(seed).sample([f for f in labels if f >= half and labels[f]], shots))
    capture, records, n = cv2.VideoCapture(str(next(folder.glob("*.mp4")))), [], 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if n in chosen:
            path, (h, w) = Path(target) / f"{n}.png", frame.shape[:2]
            cv2.imencode(".png", frame)[1].tofile(str(path))
            records.append({"path": str(path), "height": h, "width": w,
                            "boxes": [[float(v) for q in a["bbox"] for v in q] for a in labels[n]],
                            "rles": [polygons_to_rle(a["segmentation"], h, w) for a in labels[n]]})
        n += 1
    capture.release()
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--weights", type=Path, default=Path("weights/mask_rcnn_mouse.pth"))
    p.add_argument("--iterations", type=int, default=800)
    p.add_argument("--replay", type=int, default=200, help="images of the original training set")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("weights/mask_rcnn_mouse_demo.pth"))
    p.add_argument("--results", type=Path, default=Path("results/few_shot_demo.json"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, tests, training = args.data / "detection_datasets", {}, []
    for name, shown in SETUPS.items():
        records = load_records(images / name)
        sample = records[shown]["path"]
        # One spare image, in case the sample would be among the training images.
        few, tests[name] = few_shot_split(records, 21, args.seed)
        training += [r for r in few if r["path"] != sample][:20]
    # The same 1,503 training images as in pretrain.py; its test images stay unused.
    aer = load_records(images / PRETRAIN)
    original, _ = few_shot_split(aer, len(aer), seed=0, test_size=700)
    training += random.Random(args.seed).sample([r for r in original if r["boxes"]], args.replay)

    folder = args.data / "tracking_datasets" / VIDEO
    truth = read_truth(folder)
    half = (max(truth) + 1) // 2

    def score(path):
        model = load_model(path)
        report = {n: evaluate(model, t, device)["segm_AP75"] for n, t in tests.items()}
        tracks, _ = track_video(model.eval().to(device), next(folder.glob("*.mp4")), device, 2,
                                max_frames=half)
        first = {f: v for f, v in truth.items() if f < half and v}
        report["infrared video, first half (MOTA)"] = round(multi_object_accuracy(first, tracks)["MOTA"], 2)
        return report

    before = score(args.weights)
    with tempfile.TemporaryDirectory() as target:
        training += video_records(folder, target, 50, args.seed)
        print(f"{len(training)} training images", flush=True)
        set_seed(args.seed)
        model, steps = load_model(args.weights), args.iterations
        train(model, training, device, steps, batch_size=4, lr=0.0025, warmup=100,
              decay_at=(int(steps * 0.75),), workers=4, history=[])
    torch.save(half_precision(model.state_dict()), args.out)
    after = score(args.out)
    for name in before:
        print(f"{name:45s} {before[name]:6.1f} -> {after[name]:6.1f}")
    args.results.write_text(json.dumps({"training_images": len(training), "before": before,
                                        "after": after}, indent=1))


if __name__ == "__main__":
    main()

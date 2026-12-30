"""50-shot tracking on the infrared video, as in Fig. 4 of the paper.

The 50 training frames come from the second half of the video and the score is
measured on the first half, so no test frame is used for training. Both halves show
the same mice and cage, so this measures adaptation to one setup, not generalization.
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
from damm.data import polygons_to_rle
from damm.model import half_precision, load_model
from damm.sort import multi_object_accuracy
from damm.train import set_seed, train
from track import read_truth, track_video


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path,
                   default=Path("data/tracking_datasets/multi_animal_tracking/multi_ir_lighting"))
    p.add_argument("--weights", type=Path, default=Path("weights/mask_rcnn_mouse.pth"))
    p.add_argument("--shots", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--out", type=Path, default=Path("weights/mask_rcnn_mouse_video.pth"))
    p.add_argument("--results", type=Path, default=Path("results/tracking_fewshot.json"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    video = next(args.data.glob("*.mp4"))
    truth = read_truth(args.data)
    animals, half = max(map(len, truth.values())), (max(truth) + 1) // 2
    test = {f: v for f, v in truth.items() if f < half and v}
    labels = {int(f["frame_id"]): f["annotations"]
              for f in json.loads((args.data / "metadata.json").read_text())["annotations"]}
    chosen = set(random.Random(args.seed).sample(
        [f for f in labels if f >= half and labels[f]], args.shots))

    def score(model):
        tracks, _ = track_video(model.eval().to(device), video, device, animals, max_frames=half)
        return multi_object_accuracy(test, tracks)

    before = score(load_model(args.weights))
    print("before:", before, flush=True)
    with tempfile.TemporaryDirectory() as folder:
        capture, records, n = cv2.VideoCapture(str(video)), [], 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if n in chosen:
                path, (h, w) = Path(folder) / f"{n}.png", frame.shape[:2]
                cv2.imencode(".png", frame)[1].tofile(str(path))
                records.append({"path": str(path), "height": h, "width": w,
                                "boxes": [[float(v) for q in a["bbox"] for v in q] for a in labels[n]],
                                "rles": [polygons_to_rle(a["segmentation"], h, w) for a in labels[n]]})
            n += 1
        capture.release()
        set_seed(args.seed)
        model = load_model(args.weights)
        train(model, records, device, args.iterations, batch_size=2, lr=0.0025, warmup=50, workers=2)
    torch.save(half_precision(model.state_dict()), args.out)
    after = score(load_model(args.out))
    print("after: ", after)
    args.results.write_text(json.dumps(
        {"video": args.data.name, "train_images": len(records), "test_frames": len(test),
         "before": before, "after": after}, indent=1))


if __name__ == "__main__":
    main()

"""Stage 3 - tracking with SORT on the annotated videos.

Single-animal videos are scored with TA50, multi-animal videos with MOTA50.
With --render an annotated video is written for each clip.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damm.data import to_tensor
from damm.model import load_model
from damm.sort import Sort, multi_object_accuracy, single_object_accuracy

COLORS = [(66, 135, 245), (80, 200, 80), (60, 60, 230), (200, 80, 200), (40, 200, 230)]


def read_truth(folder):
    truth = {}
    for frame in json.loads((folder / "metadata.json").read_text())["annotations"]:
        truth[int(frame["frame_id"])] = [
            (a["tracking_id"], [float(v) for point in a["bbox"] for v in point])
            for a in frame["annotations"]]
    return truth


@torch.inference_mode()
def track_video(model, path, device, animals, threshold=0.5, max_age=25, min_hits=1,
                iou=0.1, out=None, max_frames=None, progress=None):
    """Return {frame: [(track id, box)]} and the processing speed in frames/s."""
    capture = cv2.VideoCapture(str(path))
    tracker = Sort(max_age, min_hits, iou, max_tracks=animals)
    tracks, writer, n, start = {}, None, 0, time.time()
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    if max_frames is not None:
        total = min(total, max_frames)
    while max_frames is None or n < max_frames:
        ok, frame = capture.read()
        if not ok:
            break
        image = to_tensor(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            pred = model([image])[0]
        keep = (pred["scores"] >= threshold).nonzero()[:, 0][:animals]  # sorted by score
        boxes = pred["boxes"][keep].float().cpu().numpy()
        tracks[n] = tracker.update(boxes)
        if out is not None:
            if "masks" in pred and len(keep):
                mask = (pred["masks"][keep, 0] > 0.5).any(0).cpu().numpy()
                frame[mask] = (0.6 * frame[mask] + 0.4 * np.array([0, 220, 255])).astype(np.uint8)
            for i, box in tracks[n]:
                x1, y1, x2, y2 = (int(v) for v in box)
                color = COLORS[i % len(COLORS)]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"mouse {i}", (x1, max(12, y1 - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
            if writer is None:
                fps = capture.get(cv2.CAP_PROP_FPS) or 25
                codec = "VP80" if str(out).endswith(".webm") else "mp4v"
                writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*codec), fps,
                                         frame.shape[1::-1])
            writer.write(frame)
        n += 1
        if progress is not None:
            progress(min(1.0, n / total))
    capture.release()
    if writer is not None:
        writer.release()
    return tracks, n / max(time.time() - start, 1e-6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/tracking_datasets"))
    p.add_argument("--weights", type=Path, default=Path("weights/mask_rcnn_mouse.pth"))
    p.add_argument("--model", choices=["mask", "released", "paper"], default="mask")
    p.add_argument("--video", type=Path, help="track one video of your own instead")
    p.add_argument("--animals", type=int, default=1, help="number of animals in --video")
    p.add_argument("--max-frames", type=int)
    p.add_argument("--render", type=Path, help="folder for annotated videos")
    p.add_argument("--out", type=Path, default=Path("results/tracking.json"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.weights, args.model).eval().to(device)
    if args.render:
        args.render.mkdir(parents=True, exist_ok=True)
    if args.video:
        out = (args.render or Path(".")) / f"{args.video.stem}_tracked.mp4"
        _, fps = track_video(model, args.video, device, args.animals, out=out,
                             max_frames=args.max_frames)
        print(f"wrote {out} ({fps:.1f} frames/s)")
        return

    rows = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {r["video"] for r in rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for kind in ("single", "multi"):
        for folder in sorted((args.data / f"{kind}_animal_tracking").iterdir()):
            videos = list(folder.glob("*.mp4")) if folder.is_dir() else []
            if not videos or folder.name in done:
                continue
            truth = read_truth(folder)
            animals = max(len(v) for v in truth.values())
            out = args.render / f"{folder.name}.mp4" if args.render else None
            # Some clips are only annotated at the beginning; stop after the last label.
            frames = max(truth) + 1
            if args.max_frames:
                frames = min(frames, args.max_frames)
            tracks, fps = track_video(model, videos[0], device, animals, out=out,
                                      max_frames=frames)
            truth = {f: v for f, v in truth.items() if f in tracks and v}
            row = {"kind": kind, "video": folder.name, "animals": animals,
                   "frames": len(truth), "fps": round(fps, 1)}
            if kind == "single":
                row["TA50"] = round(single_object_accuracy(truth, tracks), 2)
            else:
                m = multi_object_accuracy(truth, tracks)
                row.update(m, MOTA=round(m["MOTA"], 2))
            rows.append(row)
            print(row, flush=True)
            args.out.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

"""Live demo: detect mice in an image or track them in a video, in the browser.

    python demo.py            # then open http://127.0.0.1:7860
    python demo.py --cpu      # do not use the graphics card
    python demo.py --share    # also create a temporary public link

Everything runs on this computer. Without --share nothing is sent to the internet;
with it, anyone who has the link can use the demo while this window stays open.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from damm.data import to_tensor
from damm.model import load_model
from track import COLORS, track_video

MODELS = {"Few-shot: + a few images of every demo place (boxes + masks)":
              ("mask", ROOT / "weights/mask_rcnn_mouse_demo.pth"),
          "Our Mask R-CNN, paper settings (boxes + masks)":
              ("paper", ROOT / "weights/mask_rcnn_mouse_paper.pth"),
          "Our Mask R-CNN, short training (boxes + masks)":
              ("mask", ROOT / "weights/mask_rcnn_mouse.pth"),
          "Released DAMM weights (boxes only)": ("released", ROOT / "weights/DAMM_weights.pth")}
AVAILABLE = [name for name, (_, path) in MODELS.items() if path.exists()]
SAMPLES = ROOT / "samples"
DEVICE = torch.device("cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu")
loaded = {}


def get_model(name):
    if name not in loaded:
        kind, path = MODELS[name]
        loaded[name] = load_model(path, kind).eval().to(DEVICE)
    return loaded[name]


@torch.inference_mode()
def detect(image, model_name, threshold):
    if image is None:
        return None, "", []
    model = get_model(model_name)
    start = time.time()
    with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
        out = model([to_tensor(image).to(DEVICE)])[0]
    keep = out["scores"] >= threshold
    boxes, scores = out["boxes"][keep].float().cpu().numpy(), out["scores"][keep].float().cpu().numpy()
    masks = (out["masks"][keep, 0] > 0.5).cpu().numpy() if "masks" in out else [None] * len(boxes)
    elapsed = time.time() - start

    view = image.copy()
    size = max(image.shape[:2])
    line, font = max(2, size // 400), max(0.5, size / 1100)
    rows = []
    for i, (box, score, mask) in enumerate(zip(boxes, scores, masks)):
        color = COLORS[i % len(COLORS)][::-1]  # COLORS is BGR, the image is RGB
        if mask is not None:
            view[mask] = (0.5 * view[mask] + 0.5 * np.array(color)).astype(np.uint8)
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(view, (x1, y1), (x2, y2), color, line)
        cv2.putText(view, f"{score:.2f}", (x1, max(int(22 * font), y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, font, color, line, cv2.LINE_AA)
        rows.append([i + 1, f"{score:.1%}", f"{x2 - x1} x {y2 - y1}",
                     int(mask.sum()) if mask is not None else "-"])
    noun = "mouse" if len(rows) == 1 else "mice"
    return view, f"### {len(rows)} {noun} found\n{elapsed:.2f} s on {DEVICE.type.upper()}", rows


def draw_paths(video, tracks):
    """Draw every animal's path on the first frame and measure its length."""
    capture = cv2.VideoCapture(str(video))
    _, canvas = capture.read()
    capture.release()
    canvas = (canvas * 0.6).astype(np.uint8)
    paths = {}
    for frame in sorted(tracks):
        for i, (x1, y1, x2, y2) in tracks[frame]:
            paths.setdefault(i, []).append(((x1 + x2) / 2, (y1 + y2) / 2))
    rows = []
    for i, points in sorted(paths.items()):
        points = np.array(points)
        cv2.polylines(canvas, [points.round().astype(np.int32)], False,
                      COLORS[i % len(COLORS)], 2, cv2.LINE_AA)
        distance = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        rows.append([i, len(points), f"{100 * len(points) / len(tracks):.0f}%", int(distance)])
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB), rows


def track(video, model_name, animals, seconds, threshold, progress=gr.Progress()):
    if video is None:
        raise gr.Error("Choose a video first.")
    model = get_model(model_name)
    capture = cv2.VideoCapture(video)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25
    capture.release()
    out = Path(tempfile.mkdtemp()) / "tracked.webm"  # WebM plays in every browser
    tracks, speed = track_video(model, video, DEVICE, int(animals), threshold=threshold, out=out,
                                max_frames=max(1, int(seconds * fps)),
                                progress=lambda x: progress(x, desc="Tracking"))
    if not tracks:
        raise gr.Error("This video could not be read.")
    paths, rows = draw_paths(video, tracks)
    return (str(out), paths,
            f"### {len(tracks)} frames tracked\n{speed:.1f} frames/s on {DEVICE.type.upper()}", rows)


def build():
    with gr.Blocks(title="Mouse detection and tracking") as app:
        gr.Markdown("# Mouse detection and tracking with Mask R-CNN\n"
                    "Based on DAMM, Kaul et al., *Scientific Reports* 2024. "
                    "Pick a sample or upload your own file.")
        with gr.Row():
            model = gr.Dropdown(AVAILABLE, value=AVAILABLE[0], label="Model")
            threshold = gr.Slider(0.1, 0.95, 0.5, step=0.05, label="Confidence threshold")
        with gr.Tab("Image"):
            with gr.Row():
                with gr.Column():
                    image = gr.Image(label="Input", type="numpy", height=420)
                    run = gr.Button("Detect again", variant="primary")
                with gr.Column():
                    result = gr.Image(label="Detections", height=420)
                    info = gr.Markdown()
                    table = gr.Dataframe(headers=["Animal", "Confidence", "Box (px)", "Mask area (px)"],
                                         interactive=False)
            gr.Examples([str(p) for p in sorted(SAMPLES.glob("*.jpg"))], image,
                        label="Sample images (our model has not seen them in training)")
            # Runs by itself for a new image, and again when a setting changes.
            gr.on([image.change, run.click, threshold.release, model.change], detect,
                  [image, model, threshold], [result, info, table], show_progress="minimal")
        with gr.Tab("Video"):
            with gr.Row():
                with gr.Column():
                    video = gr.Video(label="Input", height=420)
                    with gr.Row():
                        animals = gr.Number(2, label="Number of animals", precision=0, minimum=1, maximum=10)
                        seconds = gr.Slider(1, 60, 10, step=1, label="Seconds to track")
                    go = gr.Button("Track", variant="primary")
                    gr.Examples([[str(p)] for p in sorted(SAMPLES.glob("*.mp4"))], [video],
                                label="Sample videos (2 mice): infrared light (hard), operant chamber (easier)")
                with gr.Column():
                    tracked = gr.Video(label="Tracked", height=420, autoplay=True)
                    video_info = gr.Markdown()
            with gr.Row():
                paths = gr.Image(label="Movement paths", height=320)
                path_table = gr.Dataframe(headers=["Track", "Frames", "Visible", "Distance (px)"],
                                          interactive=False)
            go.click(track, [video, model, animals, seconds, threshold],
                     [tracked, paths, video_info, path_table])
    return app


if __name__ == "__main__":
    if not AVAILABLE:
        sys.exit("No model found. Run: python scripts/download.py --only weights")
    print("Loading the model...", flush=True)
    get_model(AVAILABLE[0])
    detect(np.zeros((480, 640, 3), np.uint8), AVAILABLE[0], 0.5)  # warm up, so the first click is fast
    build().queue().launch(server_name="127.0.0.1", inbrowser="--no-browser" not in sys.argv,
                           share="--share" in sys.argv,
                           theme=gr.themes.Soft(font=["Segoe UI", "Arial", "sans-serif"],
                                                font_mono=["Consolas", "monospace"]))

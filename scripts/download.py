"""Download the public DAMM dataset and the authors' released weights.

Files are fetched in parallel chunks and can be resumed: finished chunks are
kept in a `.parts` folder until the whole file has been assembled.

    python scripts/download.py                       # weights + detection + tracking
    python scripts/download.py --only weights
"""
import argparse
import re
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HF = "https://huggingface.co/datasets/gauravkaul/DAMM_mouse_detection/resolve/main/"
# File ids published by the authors in their Colab notebooks.
DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
FILES = {
    "weights": [("DAMM_config.yaml", DRIVE + "1NLmbKcRGKp2dwLq8MrEgzStkbVFCI5kL"),
                ("DAMM_weights.pth", DRIVE + "1h-mcRC8tFcr3zL88rPZqYeLxgdkOtt60")],
    "lvis": [("lvis_mask_rcnn_r50.pkl",
              "https://dl.fbaipublicfiles.com/detectron2/LVISv0.5-InstanceSegmentation/"
              "mask_rcnn_R_50_FPN_1x/144219072/model_final_571f7c.pkl")],
    "detection": [("detection_datasets.zip", HF + "detection_datasets.zip")],
    "tracking": [("tracking_datasets.zip", HF + "tracking_datasets.zip")],
}
CHUNK = 8 * 1024 * 1024


def request(url, start, end):
    headers = {"Range": f"bytes={start}-{end}", "User-Agent": "Mozilla/5.0"}
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def remote_size(url):
    with request(url, 0, 0) as r:
        match = re.search(r"/(\d+)$", r.headers.get("Content-Range", ""))
    if not match:
        raise RuntimeError(f"server does not support partial downloads: {url}")
    return int(match.group(1))


def fetch_part(url, start, end, path, retries=8):
    want = end - start + 1
    if path.exists() and path.stat().st_size == want:
        return
    for attempt in range(retries):
        try:
            with request(url, start, end) as r:
                data = r.read()
            if len(data) != want:
                raise OSError(f"short read: {len(data)} of {want}")
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
            return
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def download(url, dest, workers):
    size = remote_size(url)
    if dest.exists() and dest.stat().st_size == size:
        print(f"{dest.name}: already downloaded")
        return
    parts = dest.with_name(dest.name + ".parts")
    parts.mkdir(parents=True, exist_ok=True)
    jobs = [(url, s, min(s + CHUNK, size) - 1, parts / f"{s:012d}.bin")
            for s in range(0, size, CHUNK)]
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for _ in pool.map(lambda job: fetch_part(*job), jobs):
            done += 1
            if done % 10 == 0 or done == len(jobs):
                print(f"{dest.name}: {done}/{len(jobs)} chunks", flush=True)
    with open(dest, "wb") as out:
        for *_, part in jobs:
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out)
    shutil.rmtree(parts)


def extract(archive, target):
    root = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            if not (root / name).resolve().is_relative_to(root):
                raise RuntimeError(f"unsafe path in archive: {name}")
        z.extractall(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", choices=list(FILES), nargs="+", default=list(FILES))
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--weights-dir", type=Path, default=Path("weights"))
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    for group in args.only:
        folder = args.weights_dir if group in ("weights", "lvis") else args.data_dir
        folder.mkdir(parents=True, exist_ok=True)
        for name, url in FILES[group]:
            download(url, folder / name, args.workers)
            if name.endswith(".zip"):
                print(f"extracting {name}")
                extract(folder / name, folder)


if __name__ == "__main__":
    main()

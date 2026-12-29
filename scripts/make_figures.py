"""Turn the JSON results into tables (results/summary.md) and figures."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damm.data import CHALLENGE, LES, PAES, few_shot_split, load_records, read_image, to_tensor
from damm.model import load_model

SHADES = ["#b7d3f2", "#5b9bd5", "#1f4e8c", "#0b1f3a"]


def short(name):
    return name.split("/")[-1]


def load(path):
    return json.loads(path.read_text()) if path.exists() else []


def table(runs, metric):
    """{dataset: {shots: (mean, std)}}"""
    out = {}
    for name in dict.fromkeys(r["dataset"] for r in runs):
        rows = [r for r in runs if r["dataset"] == name]
        out[name] = {}
        for shots in sorted({r["shots"] for r in rows}):
            values = [r[metric] for r in rows if r["shots"] == shots]
            # One split has no spread, so its deviation is left out.
            out[name][shots] = (np.mean(values), np.std(values) if len(values) > 1 else None)
    return out


def markdown(data, title):
    shots = sorted({s for v in data.values() for s in v})
    lines = [f"### {title}", "", "| Setup | " + " | ".join(f"{s}-shot" for s in shots) + " |",
             "|---|" + "---|" * len(shots)]
    for name, v in data.items():
        cells = ["-" if s not in v else f"{v[s][0]:.1f}" if v[s][1] is None
                 else f"{v[s][0]:.1f} ± {v[s][1]:.1f}" for s in shots]
        lines.append(f"| {short(name)} | " + " | ".join(cells) + " |")
    means = [np.mean([v[s][0] for v in data.values() if s in v]) for s in shots]
    lines.append("| **Mean** | " + " | ".join(f"**{m:.1f}**" for m in means) + " |")
    return "\n".join(lines) + "\n"


def bars(data, title, ylabel, path):
    shots = sorted({s for v in data.values() for s in v})
    x, width = np.arange(len(data)), 0.8 / len(shots)
    fig, ax = plt.subplots(figsize=(max(7, 1.0 * len(data)), 4.2))
    for i, s in enumerate(shots):
        mean = [v.get(s, (np.nan, 0))[0] for v in data.values()]
        std = [v.get(s, (np.nan, 0))[1] for v in data.values()]
        std = None if None in std else std
        ax.bar(x + (i - (len(shots) - 1) / 2) * width, mean, width, yerr=std, capsize=2,
               color=SHADES[i % len(SHADES)], label=f"{s}-shot")
    ax.set_xticks(x, [short(n) for n in data], rotation=30, ha="right")
    ax.set(ylabel=ylabel, ylim=(0, 105))
    ax.set_title(title, loc="left", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=len(shots), loc="lower right", bbox_to_anchor=(1, 0.99),
              fontsize=9, handlelength=1.2, columnspacing=1)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


@torch.inference_mode()
def examples(model, data_dir, names, device, path, threshold=0.5):
    fig, axes = plt.subplots(2, (len(names) + 1) // 2, figsize=(3.4 * ((len(names) + 1) // 2), 6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        record = few_shot_split(load_records(data_dir / name), 0, seed=0)[1][0]
        image = read_image(record["path"])
        pred = model([to_tensor(image).to(device)])[0]
        keep = pred["scores"] >= threshold
        view = image.astype(float)
        for mask in (pred["masks"][keep, 0] > 0.5).cpu().numpy():
            view[mask] = 0.5 * view[mask] + 0.5 * np.array([255, 170, 0])
        ax.imshow(view.astype(np.uint8))
        for (x1, y1, x2, y2), s in zip(pred["boxes"][keep].tolist(), pred["scores"][keep].tolist()):
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#00c853", lw=1.5))
            ax.text(x1, y1 - 3, f"{s:.2f}", color="#00c853", fontsize=8)
        ax.set_title(short(name), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data/detection_datasets"))
    p.add_argument("--weights", type=Path, default=Path("weights/mask_rcnn_mouse.pth"))
    p.add_argument("--model", choices=["mask", "paper"], default="mask")
    args = p.parse_args()
    figures = args.results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    text = ["# Results", ""]

    pre = load(args.results / "pretrain.json")
    if pre:
        text += ["### Pretraining set", "", "| Split | Box AP75 | Mask AP75 | Mask AP |", "|---|---|---|---|"]
        for split, m in pre["metrics"].items():
            text.append(f"| {split} | {m['bbox_AP75']:.1f} | {m['segm_AP75']:.1f} | {m['segm_AP']:.1f} |")
        text.append("")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        steps = [h["step"] for h in pre["history"]]
        ax.plot(steps, [h["loss"] for h in pre["history"]], color="#1f4e8c", label="total")
        ax.plot(steps, [h["loss_mask"] for h in pre["history"]], color="#e07b39", label="mask")
        ax.set(xlabel="iteration", ylabel="loss", title="Pretraining loss")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.savefig(figures / "pretrain_loss.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    runs = load(args.results / "few_shot.json")
    released = load(args.results / "few_shot_released.json")
    for group, title in (("les", "Lab setups (Detect-LES)"),
                         ("paes", "Public setups (Detect-PAES)"),
                         ("challenge", "Challenge setups")):
        rows = [r for r in runs if r["group"] == group]
        if rows:
            data = table(rows, "segm_AP75")
            text.append(markdown(data, f"{title} - our Mask R-CNN, mask AP75"))
            bars(data, title, "Mask AP75 (%)", figures / f"few_shot_{group}.png")
        rows = [r for r in released if r["group"] == group]
        if rows:
            text.append(markdown(table(rows, "bbox_AP75"),
                                 f"{title} - released DAMM weights, box AP75"))

    for file, title in (("tracking.json", "our Mask R-CNN"),
                        ("tracking_released.json", "released DAMM weights")):
        rows = load(args.results / file)
        if rows:
            text += [f"### Zero-shot tracking with SORT - {title}", "",
                     "| Video | Animals | Frames | Metric | Score | ID switches |", "|---|---|---|---|---|---|"]
            for r in rows:
                metric = "TA50" if r["kind"] == "single" else "MOTA"
                text.append(f"| {r['video']} | {r['animals']} | {r['frames']} | {metric} | "
                            f"{r[metric]:.1f} | {r.get('id_switches', '-')} |")
            text.append("")
    (args.results / "summary.md").write_text("\n".join(text), encoding="utf-8")

    if args.weights.exists():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_model(args.weights, args.model).eval().to(device)
        examples(model, args.data, (LES + PAES)[:12], device, figures / "examples.png")
        examples(model, args.data, CHALLENGE[::3], device, figures / "examples_challenge.png")
    print(f"wrote {args.results / 'summary.md'} and {figures}")


if __name__ == "__main__":
    main()

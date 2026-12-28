"""Stage 1 - train Mask R-CNN on the AER pretraining set.

As in the paper, the annotated images are split into 200 validation, 500 test
and about 1,500 training images.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damm.data import PRETRAIN, few_shot_split, load_records
from damm.evaluate import evaluate
from damm.model import build_mask_rcnn, half_precision, load_model
from damm.paper import build_paper_model
from damm.train import set_seed, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/detection_datasets"))
    p.add_argument("--iterations", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("weights/mask_rcnn_mouse.pth"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--paper", action="store_true",
                   help="settings of the paper: LVIS weights, 10,000 iterations, batch size 8")
    p.add_argument("--lvis", type=Path, default=Path("weights/lvis_mask_rcnn_r50.pkl"))
    p.add_argument("--micro-batch", type=int, help="images per GPU pass (default: the batch size)")
    p.add_argument("--checkpoint", type=Path, help="save progress here and continue from it")
    if p.parse_known_args()[0].paper:
        p.set_defaults(iterations=10_000, batch_size=8, lr=1e-3, weight_decay=1e-3, micro_batch=4,
                       out=Path("weights/mask_rcnn_mouse_paper.pth"), results=Path("results/paper"),
                       checkpoint=Path("weights/pretrain_paper.ckpt"))
    args = p.parse_args()

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_records(args.data / PRETRAIN)
    train_set, held_out = few_shot_split(records, len(records), seed=0, test_size=700)
    val_set, test_set = held_out[:200], held_out[200:]
    print(f"train {len(train_set)}  val {len(val_set)}  test {len(test_set)}  on {device}")

    model, history = build_paper_model(args.lvis) if args.paper else build_mask_rcnn("coco"), []
    steps = args.iterations
    train(model, train_set, device, steps, args.batch_size, args.lr, args.weight_decay,
          decay_at=() if args.paper else (int(steps * 0.7), int(steps * 0.9)),
          workers=args.workers, history=history, micro_batch=args.micro_batch,
          paper=args.paper, checkpoint=args.checkpoint)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Half precision keeps the file below GitHub's 100 MB limit. The metrics below
    # are measured on the saved file, not on the full-precision weights.
    torch.save(half_precision(model.state_dict()), args.out)
    model = load_model(args.out, "paper" if args.paper else "mask")

    metrics = {"val": evaluate(model, val_set, device, args.workers),
               "test": evaluate(model, test_set, device, args.workers)}
    print(json.dumps(metrics, indent=2))
    args.results.mkdir(parents=True, exist_ok=True)
    report = {"iterations": steps, "batch_size": args.batch_size, "lr": args.lr,
              "weight_decay": args.weight_decay, "images": len(train_set),
              "metrics": metrics, "history": history}
    (args.results / "pretrain.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

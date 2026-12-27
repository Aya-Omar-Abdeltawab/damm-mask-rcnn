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
from damm.model import build_mask_rcnn, load_mask_rcnn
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
    args = p.parse_args()

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_records(args.data / PRETRAIN)
    train_set, held_out = few_shot_split(records, len(records), seed=0, test_size=700)
    val_set, test_set = held_out[:200], held_out[200:]
    print(f"train {len(train_set)}  val {len(val_set)}  test {len(test_set)}  on {device}")

    model, history = build_mask_rcnn("coco"), []
    steps = args.iterations
    train(model, train_set, device, steps, args.batch_size, args.lr, args.weight_decay,
          decay_at=(int(steps * 0.7), int(steps * 0.9)), workers=args.workers, history=history)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Half precision keeps the file below GitHub's 100 MB limit. The metrics below
    # are measured on the saved file, not on the full-precision weights.
    torch.save({k: v.half() if v.is_floating_point() else v
                for k, v in model.state_dict().items()}, args.out)
    model = load_mask_rcnn(args.out)

    metrics = {"val": evaluate(model, val_set, device, args.workers),
               "test": evaluate(model, test_set, device, args.workers)}
    print(json.dumps(metrics, indent=2))
    args.results.mkdir(exist_ok=True)
    report = {"iterations": steps, "batch_size": args.batch_size, "lr": args.lr,
              "weight_decay": args.weight_decay, "images": len(train_set),
              "metrics": metrics, "history": history}
    (args.results / "pretrain.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

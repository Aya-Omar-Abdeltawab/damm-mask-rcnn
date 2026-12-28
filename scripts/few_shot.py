"""Stage 2 - zero-shot and few-shot evaluation on unseen experimental setups.

Every setup is split into 50 test images and N training images. The same test
images are used for every N, and the split is repeated with several seeds.
Finished runs are stored in the output file, so the script can be resumed.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damm.data import CHALLENGE, LES, PAES, few_shot_split, load_records
from damm.evaluate import evaluate
from damm.model import load_model
from damm.train import set_seed, train

GROUPS = {"les": LES, "paes": PAES, "challenge": CHALLENGE}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/detection_datasets"))
    p.add_argument("--weights", type=Path, default=Path("weights/mask_rcnn_mouse.pth"))
    p.add_argument("--model", choices=["mask", "released", "paper"], default="mask")
    p.add_argument("--groups", nargs="+", choices=list(GROUPS), default=["les", "paes"])
    p.add_argument("--shots", type=int, nargs="+", default=[0, 20, 50])
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--iterations", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", type=Path, default=Path("results/few_shot.json"))
    p.add_argument("--micro-batch", type=int, help="images per GPU pass (default: the batch size)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_model(args.weights, args.model)
    runs = json.loads(args.out.read_text()) if args.out.exists() else []
    done = {(r["dataset"], r["shots"], r["seed"]) for r in runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        # One full round over all setups per seed, so partial results cover every setup.
        for seed in range(args.seeds):
            for name in GROUPS[group]:
                records = load_records(args.data / name)
                for shots in args.shots:
                    if (name, shots, seed) in done:
                        continue
                    train_set, test_set = few_shot_split(records, shots, seed)
                    model = copy.deepcopy(base)
                    if shots:
                        set_seed(seed)
                        train(model, train_set, device, args.iterations, args.batch_size,
                              args.lr, args.weight_decay, warmup=100 if args.model == "paper" else 50,
                              workers=args.workers, micro_batch=args.micro_batch,
                              paper=args.model == "paper")
                    metrics = evaluate(model, test_set, device, args.workers)
                    runs.append({"group": group, "dataset": name, "shots": shots, "seed": seed,
                                 "train_images": len(train_set), "test_images": len(test_set),
                                 **metrics})
                    args.out.write_text(json.dumps(runs, indent=1))
                    print(f"{name:32s} shots={shots:<3d} seed={seed}  "
                          + "  ".join(f"{k}={v}" for k, v in metrics.items() if "75" in k),
                          flush=True)
                    del model
                    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

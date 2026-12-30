"""Fine-tune our Mask R-CNN on 20 images of one challenge setup, for the demo.

This is the paper's few-shot idea on a setup where the zero-shot model misses mice.
The sample image shown in the demo belongs to the 50 test images of this split, so
the model is not trained on it.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from damm.data import few_shot_split, load_records
from damm.evaluate import evaluate
from damm.model import half_precision, load_model
from damm.train import set_seed, train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path,
                   default=Path("data/detection_datasets/challenge_setups/top_white_DSLR"))
    p.add_argument("--weights", type=Path, default=Path("weights/mask_rcnn_mouse.pth"))
    p.add_argument("--shots", type=int, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--out", type=Path, default=Path("weights/mask_rcnn_mouse_fewshot.pth"))
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set, test_set = few_shot_split(load_records(args.data), args.shots, args.seed)
    print("before:", evaluate(load_model(args.weights), test_set, device))
    model = load_model(args.weights)
    set_seed(args.seed)
    train(model, train_set, device, args.iterations, batch_size=2, lr=0.0025, warmup=50, workers=2)
    torch.save(half_precision(model.state_dict()), args.out)
    print("after: ", evaluate(load_model(args.out), test_set, device))


if __name__ == "__main__":
    main()

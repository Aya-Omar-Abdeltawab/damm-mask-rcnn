# Mouse detection and tracking with Mask R-CNN

A PyTorch/torchvision implementation of the paper

> Kaul G., McDevitt J., Johnson J., Eban-Rothschild A. **DAMM for the detection and tracking of multiple animals within complex social and environmental settings.** *Scientific Reports* 14, 21366 (2024). [doi:10.1038/s41598-024-72367-2](https://doi.org/10.1038/s41598-024-72367-2)

Neuroscience labs film mice to study behaviour and brain disorders. The paper trains one Mask R-CNN on a varied set of mouse images, so that it works on new cages and cameras without extra training (zero-shot) or with only a few labelled images (few-shot). SORT then links the detections into tracks.

![Zero-shot examples](results/figures/examples.png)

## What is implemented

| Stage | Paper | File |
|---|---|---|
| Mask R-CNN, ResNet-50 FPN, one class | Detectron2 | [`damm/model.py`](damm/model.py) (torchvision) |
| Pretraining on the AER set (1,503 / 200 / 500 images) | yes | [`scripts/pretrain.py`](scripts/pretrain.py) |
| Zero-shot and few-shot evaluation, AP75 | yes | [`scripts/few_shot.py`](scripts/few_shot.py) |
| SORT tracking, TA50 and MOTA50 | yes | [`damm/sort.py`](damm/sort.py), [`scripts/track.py`](scripts/track.py) |
| Few-shot fine-tuning for the demo, and 50-shot tracking on one video | partly | `scripts/finetune_*.py` |
| The paper's own training settings | yes | [`damm/paper.py`](damm/paper.py), `pretrain.py --paper` |
| Authors' released weights without Detectron2 | - | `load_released_damm` in [`damm/model.py`](damm/model.py) |

The model, training loop, evaluation and SORT are written for this project. The dataset and the comparison weights come from the authors.

## Results

### Two versions of the model

| | Short training | Paper settings | Paper |
|---|---|---|---|
| Starting weights | COCO | LVIS | LVIS |
| Iterations x batch size | 1,500 x 4 | 10,000 x 8 | 10,000 x 8 |
| Learning rate | 0.005, with decay | 0.001 | 0.001 |
| Mask AP75, AER validation (200 images) | 92.1 | 89.6 | - |
| **Mask AP75, AER test (500 images)** | **89.0** | **87.5** | **92.1** |

Training as long as the paper did not raise the test score. On samples of the data, the long run scores 100.0 on training images and 87.0 on test images, against 97.4 and 91.7 for the short run, which points to overfitting.

### Paper-settings model

Mask AP75. Fine-tuning uses 500 iterations with batch size 8. These scores come from **one** random split of 50 test images per setup, while the paper averages five, so differences of a few points are not meaningful.

| Experiment | This project | Paper |
|---|---|---|
| Black mice in a home cage, 0 → 50 images | 68.2 → 82.0 | 85.6 → 90.9 |
| White mice in a home cage, 0 → 50 images | 65.0 → 76.8 | 71.7 → 79.7 |
| Complex enriched apparatus, 0 → 50 images | 38.2 → 57.9 | 58.1 → 63.2 |
| Rat in an operant chamber, 0 → 50 images | 25.8 → 92.7 | 26.9 → 86.4 |
| Challenge setups with white mice, 0 → 20 images | 81.1 → 92.7 | 75.7 → 91 |

15 of the 18 challenge setups were run with this model. The three left out are `grate_black_actioncam`, `grate_brown_DSLR` and `grate_brown_actioncam`; the short-training model covers all 18. Zero-shot tracking reaches TA50 of 80.4 to 100 on the six single-mouse videos and 50.9 on the rat video, and MOTA of 87.5 to 98.7 on four of the five videos with several mice and 23.6 on the infrared video. All numbers and figures are in [`results/paper/`](results/paper/summary.md).

### Short-training model

Mask AP75, average of 3 random splits (1 for the challenge setups). "Paper" is the value reported by the authors. The test splits are not identical, so read the comparison as approximate.

| Experiment | This project | Paper |
|---|---|---|
| AER test set (500 images) | 89.0 | 92.1 |
| Black mice in a home cage, 0 → 50 images | 85.7 → 89.0 | 85.6 → 90.9 |
| White mice in a home cage, 0 → 50 images | 61.5 → 67.8 | 71.7 → 79.7 |
| Complex enriched apparatus, 0 → 50 images | 43.2 → 45.4 | 58.1 → 63.2 |
| Rat in an operant chamber, 0 → 50 images | 20.6 → 82.1 | 26.9 → 86.4 |
| Challenge setups with white mice, 0 → 20 images | 72.0 → 93.2 | 75.7 → 91 |
| Challenge setups with black mice, 0 → 20 images | 67.6 → 88.6 | 62 → 88.9 |

![Challenge setups](results/figures/few_shot_challenge.png)

Zero-shot tracking with SORT reaches TA50 of 88.5 to 100 on the six single-mouse videos and 54.1 on the rat video. MOTA is 79.1 to 96.2 on four of the five videos with several mice, and 37.7 on the infrared video, where tubes hide the animals. All numbers, including the comparison with the authors' weights, are in [`results/summary.md`](results/summary.md).

What did not work well:

- **Tiny animals:** in `pennington_maze` the mouse is only about 10 pixels long. The model finds it (AP50 is 76.8 without fine-tuning) but its outline is not precise enough for AP75 (0.2, and 12.8 after 20 images).
- **Complex apparatus and white mice:** scores of the short-training model are clearly below the paper. The paper-settings model comes closer after fine-tuning.
- **Black mice in a home cage:** the paper-settings model scores below both the short-training model and the paper.
- **False positives:** in one sample image a white bottle is detected as a mouse.

### Few-shot model used in the demo

The short-training model, fine-tuned once for all places shown in the demo: 20 images of each of the six sample setups, 50 frames from the second half of the infrared video, and 200 images of the original training set. Mask AP75 on 50 held-out images per setup (one split):

| Setup | Before | After |
|---|---|---|
| `perfect_setup` | 100.0 | 100.0 |
| `black_multi_mice` | 81.5 | 88.4 |
| `colorful_multi_mice` | 57.5 | 57.2 |
| `light_dark_nest` | 97.0 | 96.7 |
| `top_white_DSLR` | 76.4 | 97.8 |
| `grate_brown_DSLR` | 24.4 | 78.0 |
| Infrared video, first half (MOTA) | 40.1 | 90.9 |

Mixing in the original images is our addition, not part of the paper. The model is only meant for these places.

### Fine-tuning on a single place, and forgetting

Before the combined model we fine-tuned the short-training model on one place at a time, as the paper does:

| Trained on | Tested on | Before | After | Script |
|---|---|---|---|---|
| 20 images of `top_white_DSLR` | 50 other images of the same setup, mask AP75 | 81.4 | 98.9 | [`finetune_demo.py`](scripts/finetune_demo.py) |
| 50 frames of the infrared video, second half | First half of the same video, MOTA | 40.1 | 87.6 | [`finetune_video.py`](scripts/finetune_video.py) |

Each model improved in its own place but got worse in others. After the infrared video, the model found none of the three mice in the `top_white_DSLR` sample; after `top_white_DSLR`, MOTA on the first 10 seconds of the operant chamber video fell from 96.4 to -5.6. This is why the demo uses the combined model. The first row uses a different random split from the table above, so the two starting scores differ. The training and test frames of the video show the same mice and cage, so its score is not directly comparable with the paper's 77.

## Live demo

On Windows, double-click `run_demo.bat`. The first run installs the packages (about 3 GB), so do it once before presenting. On other systems:

```bash
pip install -r requirements.txt
python scripts/download.py --only weights
python demo.py
```

The demo opens at http://127.0.0.1:7860 and runs on your own computer. The **Image** tab finds the mice in a picture. The **Video** tab tracks them and draws their paths. Samples are in [`samples/`](samples), taken from the authors' dataset (CC BY 4.0, images resized). The **Model** menu switches between the few-shot model for these samples, our two general models and, if downloaded, the authors' box-only weights. For pictures from other places, use the short-training model. Add `--cpu` to run without a GPU (slow for video).

## Run it

```bash
pip install -r requirements.txt        # install the CUDA build of PyTorch for GPU use
python scripts/download.py             # dataset (about 2 GB) and the authors' weights
python scripts/pretrain.py --iterations 1500
python scripts/few_shot.py --iterations 100
python scripts/track.py --render results/videos
python scripts/make_figures.py
python -m pytest
```

To train with the paper's settings (about 4 hours on an 8 GB RTX 5060 laptop GPU; an interrupted run continues where it stopped):

```bash
python scripts/download.py --only lvis
python scripts/pretrain.py --paper
```

Commands for the other experiments. Runs already stored in a results file are skipped, so use a new `--out` file to repeat them:

```bash
# challenge setups, short training
python scripts/few_shot.py --groups challenge --shots 0 20 --seeds 1 --iterations 100

# paper settings: few-shot, tracking and figures
PAPER="--model paper --weights weights/mask_rcnn_mouse_paper.pth"
FEWSHOT="--iterations 500 --batch-size 8 --micro-batch 4 --lr 0.001 --seeds 1 --out results/paper/few_shot.json"
python scripts/few_shot.py $PAPER $FEWSHOT --groups les paes --shots 0 20 50
python scripts/few_shot.py $PAPER $FEWSHOT --groups challenge --shots 0 5 10 20
python scripts/track.py $PAPER --out results/paper/tracking.json
python scripts/make_figures.py $PAPER --results results/paper

# authors' released weights (boxes only)
RELEASED="--model released --weights weights/DAMM_weights.pth"
python scripts/few_shot.py $RELEASED --shots 0 --seeds 3 --out results/few_shot_released.json
python scripts/few_shot.py $RELEASED --groups challenge --shots 0 --seeds 1 --out results/few_shot_released.json
python scripts/track.py $RELEASED --out results/tracking_released.json

# fine-tuning for the demo
python scripts/finetune_all.py
python scripts/finetune_demo.py
python scripts/finetune_video.py
```

The commands with variables are for Bash (Git Bash on Windows, or Colab).

The three models used in the demo are included in `weights/`: `mask_rcnn_mouse.pth` (short training), `mask_rcnn_mouse_paper.pth` (paper settings) and `mask_rcnn_mouse_demo.pth` (few-shot), so training can be skipped. To track your own video:

```bash
python scripts/track.py --video my_video.mp4 --animals 2 --render results/videos
```

[`notebooks/damm_demo.ipynb`](notebooks/damm_demo.ipynb) goes through the whole method and also runs on Google Colab with a GPU.

On Windows, keep the virtual environment in a short path. PyTorch's CUDA libraries fail to load when the path is too long.

## Versions used

Python 3.12.10, PyTorch 2.9.1 (CUDA 12.8), torchvision 0.24.1, NumPy 2.5.5, OpenCV 5.1.0, pycocotools 2.0.11, SciPy 1.18.1, Matplotlib 3.11.2 and Gradio 6.34.0, on Windows 11 with an NVIDIA RTX 5060 laptop GPU (8 GB). The tests use pytest 9.2.0.

## Differences from the paper

The first two points apply to the short-training model only. The model trained with `--paper` uses the paper's settings, with one random split instead of five, and the details the paper leaves out taken from the authors' published `DAMM_config.yaml`. It is written in torchvision instead of Detectron2, and each batch of 8 is processed as 2 x 4 images to fit in GPU memory.

- **Starting weights:** COCO instead of LVIS, because torchvision provides COCO weights.
- **Shorter training:** 1,500 iterations with batch size 4 instead of 10,000 with batch size 8. Few-shot fine-tuning uses 100 iterations with batch size 2 instead of 500, and 3 random splits instead of 5 (1 split for the challenge setups).
- **Learning rate:** the paper states 0.1 for fine-tuning, while the authors' code uses 0.001. We tried the paper's values (0.1, weight decay 0.01) once on the white-mouse setup: the loss became NaN at step 83. The paper-settings experiments therefore use the values from the authors' code (0.001 for both). This project uses 0.005 for pretraining and 0.0025 for fine-tuning.
- **Released weights:** the public DAMM checkpoint has `MASK_ON: false`. It predicts boxes only, so it can be compared on box AP but not on the mask AP reported in the paper. It may have been trained on images used here for testing, so it is not evaluated on the AER set.
- **Data:** 6 images of the AER set and 2 of `trimice_dlc` are listed in the metadata but missing from the public archive. Repeated entries are used once.
- **Final model:** the paper trains the model for its other experiments on all 2,200 images, including validation and test. Ours use the model trained on 1,503 images, so that the 500 test images stay unseen.
- **Not repeated:** the hyperparameter search, the curve of accuracy against training size (Fig. 1D), 50-shot tracking on all 12 videos (only the infrared video was fine-tuned, with our own split), the comparison with SuperAnimal-TopViewMouse, the behaviour experiments and the SAM annotation tool.
- **Tracking settings:** the paper gives no values except an example of 25 frames before a lost track ends. We start a track at the first detection (usual SORT: 3), match at IoU 0.1 (usual: 0.3), and never keep more tracks than there are animals. On the first 170 frames of ten videos, the usual values changed three scores: 14.7 to 8.5 on the infrared video, 84.7 to 60.0 on the mouse operant chamber, and 74.0 to 74.6 on a home cage.
- **Extra setup:** `pennington_maze` is in the released data but not among the paper's six public setups.
- **Tracking numbers in the paper:** its text and Fig. 4C-D disagree for four videos (elevated plus maze 98 or 89, mouse operant chamber 89 or 98, grayscale home cage 77 or 80, RGB home cage 80 or 77). We compare with the text.
- **Test splits:** the paper's random splits are not published (the authors' repository, its history, the dataset and their notebooks were checked), so the scores are not measured on identical images.

## Data and credits

Dataset: [gauravkaul/DAMM_mouse_detection](https://huggingface.co/datasets/gauravkaul/DAMM_mouse_detection), CC BY 4.0. Original code: [backprop64/DAMM](https://github.com/backprop64/DAMM). SORT: Bewley et al., 2016. Mask R-CNN: He et al., 2017.

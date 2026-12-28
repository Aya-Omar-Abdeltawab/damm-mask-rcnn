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

Training as long as the paper did not raise the test score. On samples of the data, the long run scores 100.0 on training images and 87.0 on test images, against 97.4 and 91.7 for the short run, which points to overfitting. The other tables below use the short-training model. Fine-tuning with the paper's protocol (five random splits) is not finished yet.

### Short-training model

Mask AP75 of our Mask R-CNN. "Paper" is the value reported by the authors. The test splits are not identical, so read the comparison as approximate.

| Experiment | This project | Paper |
|---|---|---|
| AER test set (500 images) | 89.0 | 92.1 |
| Black mice in a home cage, 0 → 50 images | 85.7 → 89.0 | 85.6 → about 90 |
| White mice in a home cage, 0 → 50 images | 61.5 → 67.8 | 71.7 → 79.7 |
| Complex enriched apparatus, 0 → 50 images | 43.2 → 45.4 | 58.1 → 63.2 |
| Rat in an operant chamber, 0 → 50 images | 20.6 → 82.1 | 26.9 without fine-tuning |
| Challenge setups with white mice, 0 → 20 images | 72.0 → 93.2 | 75.7 → 91 |
| Challenge setups with black mice, 0 → 20 images | 67.6 → 88.6 | 62 → 88.9 |

![Challenge setups](results/figures/few_shot_challenge.png)

Zero-shot tracking with SORT reaches TA50 of 88.5 to 100 on the six single-mouse videos and 54.1 on the rat video. MOTA is 79.1 to 96.2 on four of the five videos with several mice, and 37.7 on the infrared video, where tubes hide the animals. All numbers, including the comparison with the authors' weights, are in [`results/summary.md`](results/summary.md).

What did not work well:

- **Tiny animals:** in `pennington_maze` the mouse is only about 10 pixels long. The model finds it (AP50 is 76.8 without fine-tuning) but its outline is not precise enough for AP75 (0.2, and 12.8 after 20 images).
- **Complex apparatus and white mice:** scores are clearly below the paper, and more images help little. The reason is not known.
- **False positives:** in one sample image a white bottle is detected as a mouse.

## Live demo

On Windows, double-click `run_demo.bat`. The first run installs the packages (about 3 GB), so do it once before presenting. On other systems:

```bash
pip install -r requirements.txt
python scripts/download.py --only weights
python demo.py
```

The demo opens at http://127.0.0.1:7860 and runs on your own computer. The **Image** tab finds the mice in a picture. The **Video** tab tracks them and draws their paths. Samples are in [`samples/`](samples), taken from the authors' dataset (CC BY 4.0, images resized). The **Model** menu switches between our two models and, if downloaded, the authors' box-only weights. Add `--cpu` to run without a GPU (slow for video).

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

Both trained models are included (`weights/mask_rcnn_mouse.pth` and `weights/mask_rcnn_mouse_paper.pth`), so pretraining can be skipped. To track your own video:

```bash
python scripts/track.py --video my_video.mp4 --animals 2 --render results/videos
```

[`notebooks/damm_demo.ipynb`](notebooks/damm_demo.ipynb) goes through the whole method and also runs on Google Colab with a GPU.

On Windows, keep the virtual environment in a short path. PyTorch's CUDA libraries fail to load when the path is too long.

## Differences from the paper

The first two points apply to the short-training model only. The model trained with `--paper` uses the paper's settings, with the details the paper leaves out taken from the authors' published `DAMM_config.yaml`. It is written in torchvision instead of Detectron2, and each batch of 8 is processed as 2 x 4 images to fit in GPU memory.

- **Starting weights:** COCO instead of LVIS, because torchvision provides COCO weights.
- **Shorter training:** 1,500 iterations with batch size 4 instead of 10,000 with batch size 8. Few-shot fine-tuning uses 100 iterations with batch size 2 instead of 500, and 3 random splits instead of 5 (1 split for the challenge setups).
- **Learning rate:** the paper states 0.1 for fine-tuning, while the authors' code uses 0.001. This project uses 0.005 for pretraining and 0.0025 for fine-tuning.
- **Released weights:** the public DAMM checkpoint has `MASK_ON: false`. It predicts boxes only, so it can be compared on box AP but not on the mask AP reported in the paper. It may have been trained on images used here for testing, so it is not evaluated on the AER set.
- **Data:** 6 images of the AER set and 2 of `trimice_dlc` are listed in the metadata but missing from the public archive. Repeated entries are used once.
- **Test splits:** the paper's random splits are not published (the authors' repository, its history, the dataset and their notebooks were checked), so the scores are not measured on identical images.

## Data and credits

Dataset: [gauravkaul/DAMM_mouse_detection](https://huggingface.co/datasets/gauravkaul/DAMM_mouse_detection), CC BY 4.0. Original code: [backprop64/DAMM](https://github.com/backprop64/DAMM). SORT: Bewley et al., 2016. Mask R-CNN: He et al., 2017.

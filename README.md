# Mouse detection and tracking with Mask R-CNN

A PyTorch/torchvision implementation of the paper

> Kaul G., McDevitt J., Johnson J., Eban-Rothschild A. **DAMM for the detection and tracking of multiple animals within complex social and environmental settings.** *Scientific Reports* 14, 21366 (2024). [doi:10.1038/s41598-024-72367-2](https://doi.org/10.1038/s41598-024-72367-2)

Neuroscience labs film mice to study behaviour and brain disorders. The paper trains one Mask R-CNN on a varied set of mouse images, so that it works on new cages and cameras without extra training (zero-shot) or with only a few labelled images (few-shot). SORT then links the detections into tracks.

## What is implemented

| Stage | Paper | File |
|---|---|---|
| Mask R-CNN, ResNet-50 FPN, one class | Detectron2 | [`damm/model.py`](damm/model.py) (torchvision) |
| Pretraining on the AER set (1,503 / 200 / 500 images) | yes | [`scripts/pretrain.py`](scripts/pretrain.py) |
| Zero-shot and few-shot evaluation, AP75 | yes | [`scripts/few_shot.py`](scripts/few_shot.py) |
| SORT tracking, TA50 and MOTA50 | yes | [`damm/sort.py`](damm/sort.py), [`scripts/track.py`](scripts/track.py) |
| Authors' released weights without Detectron2 | - | `load_released_damm` in [`damm/model.py`](damm/model.py) |

The model, training loop, evaluation and SORT are written for this project. The dataset and the comparison weights come from the authors.

## Results so far

Our Mask R-CNN after 1,500 iterations, on the 500 held-out AER test images:

| | Box AP75 | Mask AP75 |
|---|---|---|
| This project | 88.0 | 89.0 |
| Paper (10,000 iterations) | - | 92.1 |

The few-shot and tracking results are being computed and will be added here.

## Live demo

On Windows, double-click `run_demo.bat`. The first run installs the packages (about 3 GB), so do it once before presenting. On other systems:

```bash
pip install -r requirements.txt
python scripts/download.py --only weights
python demo.py
```

The demo opens at http://127.0.0.1:7860 and runs on your own computer. The **Image** tab finds the mice in a picture. The **Video** tab tracks them and draws their paths. Samples are in [`samples/`](samples), taken from the authors' dataset (CC BY 4.0, images resized). It uses our Mask R-CNN if `weights/mask_rcnn_mouse.pth` exists, and otherwise the authors' box-only weights.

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

The trained model is included as `weights/mask_rcnn_mouse.pth`, so pretraining can be skipped. To track your own video:

```bash
python scripts/track.py --video my_video.mp4 --animals 2 --render results/videos
```

[`notebooks/damm_demo.ipynb`](notebooks/damm_demo.ipynb) goes through the whole method and also runs on Google Colab with a GPU.

On Windows, keep the virtual environment in a short path. PyTorch's CUDA libraries fail to load when the path is too long.

## Differences from the paper

- **Starting weights:** COCO instead of LVIS, because torchvision provides COCO weights.
- **Shorter training:** 1,500 iterations with batch size 4 instead of 10,000 with batch size 8. Few-shot fine-tuning uses 100 iterations with batch size 2 instead of 500, and 3 random splits instead of 5 (1 split for the challenge setups).
- **Learning rate:** the paper states 0.1 for fine-tuning, while the authors' code uses 0.001. This project uses 0.005 for pretraining and 0.0025 for fine-tuning.
- **Released weights:** the public DAMM checkpoint has `MASK_ON: false`. It predicts boxes only, so it can be compared on box AP but not on the mask AP reported in the paper. It was also trained on the full AER set, including the images used here for testing, so it is not evaluated on that set.
- **Data:** 6 images of the AER set and 2 of `trimice_dlc` are listed in the metadata but missing from the public archive. Repeated entries are used once.
- **Test splits:** the paper's random splits are not published, so the scores are not measured on identical images.

## Data and credits

Dataset: [gauravkaul/DAMM_mouse_detection](https://huggingface.co/datasets/gauravkaul/DAMM_mouse_detection), CC BY 4.0. Original code: [backprop64/DAMM](https://github.com/backprop64/DAMM). SORT: Bewley et al., 2016. Mask R-CNN: He et al., 2017.

# SketchingReality: From Freehand Scene Sketches to Photorealistic Images

This is the official implementation of "SketchingReality: From Freehand Scene Sketches to Photorealistic Images", ICLR 2026, by [Ahmed Bourouis](https://ahmedbourouis.github.io/ahmed-bourouis/), [Mikhail Bessmeltsev](https://www-labs.iro.umontreal.ca/~bmpix/), and [Yulia Gryaditskaya](https://yulia.gryaditskaya.com/).

[Project webpage](https://ahmedbourouis.github.io/SketchingReality_ICLR26/) | [Paper](https://arxiv.org/abs/2602.14648) | [OpenReview](https://openreview.net/forum?id=g5QqkCLbog)

![SketchingReality teaser](https://ahmedbourouis.github.io/SketchingReality_ICLR26/static/images/Teaser.png)

We present a sketch-to-image framework designed for real freehand scene sketches rather than edge maps extracted from photographs. The main paper pipeline in this repository uses a Stable Diffusion 2.1 backbone, a semantic sketch encoder from Scene-Sketch-Segmentation, a modulation network trained with attention supervision, and the exact 50/50 freehand-synthetic batch composition described in the paper.


## Overview

The paper method exposed in this repository is the SD2.1 training and inference path used for the ICLR 2026 model.

- Stable Diffusion 2.1 backbone at 512x512 resolution
- Semantic sketch features from the Scene-Sketch-Segmentation encoder
- Modulation network with scale and shift maps applied to the denoising prediction
- Attention supervision at 8x8, 16x16, and 32x32 decoder resolutions
- Training on the top 10% of diffusion timesteps only
- Exact 50% freehand and 50% synthetic sketches per batch

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── scripts/
│   ├── train.py
│   └── inference.py
├── src/
│   ├── data/
│   ├── losses/
│   ├── models/
│   └── training/
└── checkpoints/
```

## Usage

### Installation

Create a Python environment and install the paper dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### Download the Semantic Sketch Encoder

Clone the Scene-Sketch-Segmentation repository into the root of this project:

```bash
git clone https://github.com/AhmedBourouis/Scene-Sketch-Segmentation.git
```

Then download the checkpoint separately.

- Download `sketch_seg_best_miou.pth` from [Google Drive](https://drive.google.com/file/d/1rbyIu5ze--L_HJvYtyYlhbEsYZxDN6Vq/view?usp=sharing)
- Save it as:

```text
Scene-Sketch-Segmentation/sketch_seg_best_miou.pth
```

The training and inference code resolves this location directly.

### Download the Dataset

Download the FS-COCO-Seg dataset from the official dataset page:

- [FS-COCO-Seg](https://cvssp.org/data/fscoco-seg/)

Extract it under:

```text
fscoco-seg/
```

The raw dataset is used to build the training layout expected by this repository. After preparation, the main training and batch-inference path reads from:

```text
data/organized/
```

### Prepare the Training Data

#### 1. Generate freehand attention masks

```bash
for split in train val test; do
  python src/data/generate_sketch_attention_masks.py \
    --mode full \
    --split "$split" \
    --data_dir fscoco-seg \
    --output_dir data/attention_masks/freehand \
    --checkpoint Scene-Sketch-Segmentation/sketch_seg_best_miou.pth
done
```

#### 2. Generate synthetic sketches and synthetic attention masks

This step expects Segment Anything and GroundingDINO checkpoints. A typical layout is:

```text
checkpoints/sam_vit_h_4b8939.pth
checkpoints/groundingdino_swint_ogc.pth
```

If you have a local PiDiNet checkout in `pidinet/`, the script uses it for sketch generation. Otherwise it falls back to Canny edges.

```bash
for split in train val test; do
  python src/data/generate_synthetic_data.py \
    --mode full \
    --split "$split" \
    --data_dir fscoco-seg \
    --freehand_mask_dir data/attention_masks/freehand \
    --output_dir data/synthetic \
    --sam_checkpoint checkpoints/sam_vit_h_4b8939.pth \
    --grounding_dino_checkpoint checkpoints/groundingdino_swint_ogc.pth
done
```

#### 3. Organize everything into the paper training layout

```bash
python src/data/organize_data.py --output-dir data/organized
```

This produces the structure used by training and batch inference:

```text
data/organized/
├── train/
│   ├── images/
│   ├── sketches/freehand/
│   ├── sketches/synthetic/
│   ├── captions/
│   └── attention_masks/
├── val/
└── test/
```

### Training

The paper-facing launcher is:

```bash
bash scripts/train.sh
```

You can also call the Python entry point directly:

```bash
python scripts/train.py \
  --data_root data/organized \
  --output_dir outputs/training_sd21_paper
```

The default paper path uses:

- Stable Diffusion 2.1 (`stabilityai/stable-diffusion-2-1-base`)
- 512x512 training resolution
- 5000 training iterations
- AdamW with learning rate `1e-5`
- top 10% of diffusion timesteps during training
- attention supervision on 8x8, 16x16, and 32x32 decoder cross-attention maps
- 50% freehand and 50% synthetic sketches per batch

### Inference

#### Single image

```bash
python scripts/inference.py \
  --checkpoint outputs/training_sd21_paper/checkpoint_latest.pt \
  --sketch path/to/sketch.png \
  --prompt "a horse standing in a field" \
  --output outputs/example.png
```

#### Batch inference on an organized split

```bash
python scripts/inference.py \
  --checkpoint outputs/training_sd21_paper/checkpoint_latest.pt \
  --data_root data/organized \
  --split test \
  --sketch_type freehand \
  --output_dir outputs/inference_test
```

Inference follows the paper setup: DDIM sampling with 50 steps, and modulation is applied only on the top 10% of diffusion timesteps.

## Citation

If you find this useful in your research, please consider citing:

```bibtex
@inproceedings{
bourouis2026sketchingreality,
title={SketchingReality: From Freehand Scene Sketches to Photorealistic Images},
author={Ahmed Bourouis and Mikhail Bessmeltsev and Yulia Gryaditskaya},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=g5QqkCLbog}
}
```

## Questions

For any questions, please contact Ahmed Bourouis at [bourouis17@gmail.com](mailto:bourouis17@gmail.com).

## Acknowledgements

This repository builds on the released Scene-Sketch-Segmentation codebase for semantic sketch understanding, and uses the official FS-COCO-Seg dataset for training and evaluation. We thank the authors of these resources for making them available.

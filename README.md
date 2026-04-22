# SketchingReality: From Freehand Scene Sketches to Photorealistic Images

This is the implementation of "SketchingReality: From Freehand Scene Sketches to Photorealistic Images", ICLR 2026, by [Ahmed Bourouis](https://ahmedbourouis.github.io/ahmed-bourouis/), [Mikhail Bessmeltsev](https://www-labs.iro.umontreal.ca/~bmpix/), and [Yulia Gryaditskaya](https://yulia.gryaditskaya.com/).

[Project webpage](https://ahmedbourouis.github.io/SketchingReality_ICLR26/) | [Paper](https://arxiv.org/abs/2602.14648) 

![SketchingReality teaser](https://ahmedbourouis.github.io/SketchingReality_ICLR26/static/images/Teaser.png)

We present a sketch-to-image framework designed for human-drawen freehand scene sketches. The main pipeline uses a Stable Diffusion 2.1 backbone, a semantic sketch encoder from Scene-Sketch-Segmentation, a modulation network trained with attention supervision, and 50/50 freehand-synthetic batch composition.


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
- 720x720 training resolution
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

Inference follows DDIM sampling with 50 steps, and modulation is applied only on the top 10% of diffusion timesteps.

## Citation

If you find this useful in your research, please consider citing:

```bibtex
@article{bourouis2026sketchingreality,
  title={SketchingReality: From Freehand Scene Sketches To Photorealistic Images},
  author={Bourouis, Ahmed and Bessmeltsev, Mikhail and Gryaditskaya, Yulia},
  journal={arXiv preprint arXiv:2602.14648},
  year={2026}
}
```

## Questions

For any questions, please contact Ahmed Bourouis at [bourouis17@gmail.com](mailto:bourouis17@gmail.com).

## Acknowledgements

This repository builds on the released Scene-Sketch-Segmentation codebase for semantic sketch understanding, and uses the official FS-COCO-Seg dataset for training and evaluation. We thank the authors of these resources for making them available.

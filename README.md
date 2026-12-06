<div align="center">

# ObjectFX: Object-Effect Routing in MMDiT for Realistic Image Compositing

**Waqas Ahmed** and **Ferdous Sohel**

School of Information Technology, Murdoch University

AAAI Conference on Artificial Intelligence (AAAI-27)

</div>

---

## Overview

ObjectFX inserts a foreground object into a background image and synthesizes the shadows and reflections it induces in a single pass. It is built on FLUX.1-dev with LoRA. An Effect Field Predictor estimates where the object changes the scene, and this field is routed into the MMDiT through Field-Guided Modulation, Effect Field Tokenization and Spatially Decomposed Attention.

---

## Installation

```bash
pip install -r requirements.txt
```

Download [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and the ObjectFX checkpoint.

---

## Inference

Set the paths at the top of `tools/inference.py`:

```python
FLUX_PATH = "models/flux1-dev"
CKPT_PATH = "checkpoints/objectfx/step_00315000"

BACKGROUND = "examples/bg.jpg"
OBJECT = "examples/obj.png"
OBJECT_MASK = "examples/mask.png"
BBOX = [120, 200, 360, 440]
OUTPUT = "results/result.png"

STEPS = 28
GUIDANCE = 3.5
SEED = 42
GPU = 0
```

Then run:

```bash
python tools/inference.py
```

`BBOX` is `[x1, y1, x2, y2]` in pixels of the original background image.

---

## Training

Set the dataset and output paths in `configs/train.yaml`, then run:

```bash
python train.py --config configs/train.yaml
```

---

## Datasets

| Dataset | Download |
|---------|----------|
| ORIDa | [Hugging Face](https://huggingface.co/datasets/OridacuaPhuc/ORIDa) |
| OBER | [Hugging Face](https://huggingface.co/datasets/sczhou/OBERDataset_ObjectClear) |
| DESOBAv2 | [GitHub](https://github.com/bcmi/Object-Shadow-Generation-Dataset-DESOBAv2) |
| DEROBA | [GitHub](https://github.com/bcmi/Object-Reflection-Generation-Dataset-DEROBA) |

---

## Citation

```bibtex
@inproceedings{ahmed2027objectfx,
  title     = {ObjectFX: Object-Effect Routing in MMDiT for Realistic Image Compositing},
  author    = {Ahmed, Waqas and Sohel, Ferdous},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## Acknowledgements

This work builds on [FLUX.1-dev](https://github.com/black-forest-labs/flux) by Black Forest Labs.

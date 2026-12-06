<div align="center">

<h1>ObjectFX: Object-Effect Routing in MMDiT for Realistic Image Compositing</h1>

<p>
<b>Waqas Ahmed</b> and <b>Ferdous Sohel</b><br>
School of Information Technology, Murdoch University, Australia<br>
AAAI Conference on Artificial Intelligence (AAAI-27)
</p>

<p>
<img src="https://img.shields.io/badge/Paper-Coming%20Soon-lightgrey.svg" alt="Paper: coming soon">
<a href="#"><img src="https://img.shields.io/badge/Project%20Page-ObjectFX-blue.svg" alt="Project page"></a>
</p>

</div>

---

## Overview

**ObjectFX** is a training-based framework for realistic object compositing with joint object insertion and effect synthesis. It predicts the spatial support of object-induced effects and routes this information through MMDiT for coherent object–scene integration.

---

## Results

### Object Compositing

<div align="center">
<img src="assets/Compositing_results.png" width="900px">
</div>

### Shadow Generation

<div align="center">
<img src="assets/shadow_results.png" width="900px">
</div>

### Reflection Generation

<div align="center">
<img src="assets/reflection_results.png" width="900px">
</div>

---

## Installation

```bash
git clone https://github.com/Waqas710/ObjectFX.git
cd ObjectFX
pip install -r requirements.txt
```

---

## Pretrained Weights

Download [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) and the ObjectFX checkpoint (link coming soon).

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

### Datasets

| Dataset | Download |
|---------|----------|
| ORIDa | [![Download](https://img.shields.io/badge/Download-HuggingFace-yellow.svg)](https://huggingface.co/datasets/OridacuaPhuc/ORIDa) |
| OBER | [![Download](https://img.shields.io/badge/Download-HuggingFace-yellow.svg)](https://huggingface.co/datasets/sczhou/OBERDataset_ObjectClear) |
| DESOBAv2 | [![Download](https://img.shields.io/badge/Download-GitHub-blue.svg)](https://github.com/bcmi/Object-Shadow-Generation-Dataset-DESOBAv2) |
| DEROBA | [![Download](https://img.shields.io/badge/Download-GitHub-blue.svg)](https://github.com/bcmi/Object-Reflection-Generation-Dataset-DEROBA) |

Update the dataset paths in `configs/train.yaml` after downloading each dataset.

### Launch training

```bash
python train.py --config configs/train.yaml
```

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

This work builds upon [FLUX.1-dev](https://github.com/black-forest-labs/flux) by Black Forest Labs.

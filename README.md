# CLIP Prompt-Engineered Zero-Shot Classification

> Improve zero-shot image classification accuracy by ensembling predictions from multiple text prompt templates per class, using OpenAI's CLIP model.

## Overview

### What is this?

This project classifies images into categories without any training data by using CLIP (Contrastive Language–Image Pretraining). Instead of relying on a single text description like "a photo of a dog", it generates many different descriptions for each category — "a sculpture of a dog", "a drawing of a dog", "a photo of a small dog", etc. — and averages them to build a more robust classifier. This technique is called **prompt ensembling**.

### Why use this?

A single text prompt like `"a photo of a {class}"` is sensitive to phrasing and doesn't capture the visual diversity of a category. By averaging embeddings from 80 different templates, the classifier becomes more robust to variations in appearance, style, and context. On ImageNet, prompt ensembling improves top-1 accuracy by several percentage points over a single template — and a carefully selected subset of just 7 templates can match or exceed the full ensemble.

### When to use this?

Use this workflow when you need:

- The best possible zero-shot classification accuracy on a benchmark dataset
- To evaluate how prompt engineering affects CLIP's classification performance
- A baseline for comparing prompt strategies or CLIP model variants
- To classify images against a large label set (e.g., ImageNet's 1,000 classes) without any fine-tuning

**Example use cases:**
- Benchmarking CLIP models on ImageNet / ImageNetV2 / CIFAR-100
- Comparing prompt template strategies (full 80 vs. optimal 7)
- Classifying images with custom label sets using prompt ensembling
- Studying the effect of prompt diversity on vision-language model performance

---

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch 1.7.1+ with CUDA (GPU strongly recommended for large-scale evaluation)
- ~400MB disk space for ViT-B/32 model weights

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-openai-clip-prompt-engineered-classification.git
cd workflow-openai-clip-prompt-engineered-classification
pip install -r requirements.txt
```

For ImageNetV2 evaluation (optional):
```bash
pip install git+https://github.com/modestyachts/ImageNetV2_pytorch
```

### Basic Usage

```bash
# Evaluate on ImageNetV2 with default settings (ViT-B/32, 80 templates)
python scripts/evaluate.py

# Classify a single image
python scripts/classify_image.py path/to/image.jpg

# Classify with custom labels
python scripts/classify_image.py photo.jpg --labels "cat,dog,bird,car,airplane"
```

---

## Project Structure

```
workflow-openai-clip-prompt-engineered-classification/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default configuration (model, dataset, templates)
├── src/
│   ├── __init__.py
│   ├── classifier/
│   │   ├── __init__.py
│   │   └── builder.py            # Zero-shot classifier weight construction
│   ├── data/
│   │   ├── __init__.py
│   │   ├── imagenet_classes.py   # 1,000 curated ImageNet class names
│   │   ├── templates.py          # 80 prompt templates + optimal 7-template subset
│   │   └── datasets.py           # Dataset loading (ImageNetV2, ImageNet, CIFAR-100)
│   └── evaluation/
│       ├── __init__.py
│       └── metrics.py            # Top-k accuracy computation and eval loop
└── scripts/
    ├── evaluate.py               # Full dataset evaluation entry point
    └── classify_image.py         # Single-image classification entry point
```

**Why this structure?** This is an inference/evaluation workflow with three distinct concerns: (1) building classifier weights from text prompts, (2) managing class labels, templates, and datasets, and (3) running evaluation. The structure separates these into `classifier/`, `data/`, and `evaluation/` under `src/`, with user-facing entry points in `scripts/`.

---

## Configuration

All settings can be controlled via `config/default.yaml` or overridden with CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.name` | CLIP model variant | `ViT-B/32` |
| `model.device` | Compute device (`auto`, `cuda`, `cpu`) | `auto` |
| `dataset.name` | Evaluation dataset | `imagenetv2` |
| `templates.preset` | Template set: `full` (80) or `optimal7` (7) | `full` |
| `dataloader.batch_size` | Images per batch | `32` |
| `evaluation.topk` | Accuracy metrics to compute | `[1, 5]` |

### Available CLIP Models

| Model | Parameters | Input Size | Notes |
|-------|-----------|------------|-------|
| `RN50` | 38M | 224 | Fastest ResNet variant |
| `RN101` | 56M | 224 | |
| `RN50x4` | 87M | 288 | |
| `RN50x16` | 167M | 384 | |
| `RN50x64` | 420M | 448 | |
| `ViT-B/32` | 151M | 224 | Good speed/accuracy tradeoff |
| `ViT-B/16` | 150M | 224 | |
| `ViT-L/14` | 428M | 224 | High accuracy |
| `ViT-L/14@336px` | 428M | 336 | Highest accuracy |

---

## Detailed Usage

### Full Dataset Evaluation

```bash
# Default: ViT-B/32 on ImageNetV2 with 80 templates
python scripts/evaluate.py

# Use a larger model for higher accuracy
python scripts/evaluate.py --model ViT-L/14

# Use the optimal 7-template subset (faster, comparable accuracy)
python scripts/evaluate.py --templates optimal7

# Evaluate on CIFAR-100
python scripts/evaluate.py --dataset cifar100

# Evaluate on local ImageNet
python scripts/evaluate.py --dataset imagenet --imagenet-root /path/to/ILSVRC2012

# Custom dataset (ImageFolder format: root/class_name/image.jpg)
python scripts/evaluate.py --dataset custom --custom-root /path/to/dataset

# Adjust batch size and workers
python scripts/evaluate.py --batch-size 64 --num-workers 4

# Use a custom config file
python scripts/evaluate.py --config my_config.yaml
```

### Single Image Classification

```bash
# Classify against ImageNet 1000 classes
python scripts/classify_image.py photo.jpg

# Show more predictions
python scripts/classify_image.py photo.jpg --top-k 10

# Use custom labels
python scripts/classify_image.py photo.jpg --labels "cat,dog,bird,fish,horse"

# Use full 80-template ensemble (slower but slightly more accurate)
python scripts/classify_image.py photo.jpg --templates full

# Use a larger model
python scripts/classify_image.py photo.jpg --model ViT-L/14
```

### Expected Results

Using ViT-B/32 on ImageNetV2 (matched-frequency) with 80 templates:
- **Top-1 accuracy: ~55.93%**
- **Top-5 accuracy: ~83.36%**

The optimal 7-template subset achieves similar or slightly better results, especially on smaller models.

---

## How It Works

The workflow follows six steps:

1. **Model Loading** — Load a pretrained CLIP model (vision + text encoder)
2. **Class Label Preparation** — Define class names with manual disambiguation
3. **Template Preparation** — Select prompt templates (80 full or 7 optimal)
4. **Classifier Construction** — For each class:
   - Fill all templates with the class name → 80 text prompts
   - Encode each prompt through CLIP's text encoder
   - L2-normalize each embedding
   - Average the 80 embeddings into one vector per class
   - Re-normalize the averaged vector
   - Stack all class vectors into a weight matrix `[embed_dim, N_classes]`
5. **Image Feature Extraction** — Encode all images through CLIP's vision encoder, L2-normalize
6. **Evaluation** — Compute `logits = 100 × image_features @ classifier_weights`, measure top-k accuracy

---

## References

- [OpenAI CLIP Repository](https://github.com/openai/CLIP)
- [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020) (Radford et al., 2021)
- [Prompt Engineering for ImageNet Notebook](https://github.com/openai/CLIP/blob/main/notebooks/Prompt_Engineering_for_ImageNet.ipynb)
- [ImageNetV2](https://github.com/modestyachts/ImageNetV2_pytorch) (Recht et al., 2019)

---

## License

This project is released under the MIT License. The underlying CLIP model is subject to OpenAI's [license terms](https://github.com/openai/CLIP/blob/main/LICENSE).

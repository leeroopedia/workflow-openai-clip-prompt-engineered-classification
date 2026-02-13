#!/usr/bin/env python3
"""
Classify a single image using prompt-engineered zero-shot classification.

A simpler entry point for classifying individual images against the full
ImageNet label set (or a custom set of labels) using ensembled prompts.

Usage:
    python scripts/classify_image.py path/to/image.jpg
    python scripts/classify_image.py path/to/image.jpg --top-k 10
    python scripts/classify_image.py path/to/image.jpg --model ViT-L/14
    python scripts/classify_image.py path/to/image.jpg --labels "cat,dog,bird,fish"
    python scripts/classify_image.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
from PIL import Image

_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

import clip

from src.classifier.builder import build_zeroshot_classifier
from src.data.imagenet_classes import IMAGENET_CLASSES
from src.data.templates import IMAGENET_TEMPLATES_FULL, IMAGENET_TEMPLATES_OPTIMAL7

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "image",
        type=str,
        help="Path to the image to classify",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="ViT-B/32",
        help="CLIP model name (default: ViT-B/32)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Comma-separated list of custom class labels (default: ImageNet 1000 classes)",
    )
    parser.add_argument(
        "--templates",
        type=str,
        default="optimal7",
        choices=["full", "optimal7"],
        help="Template preset (default: optimal7 for speed with single images)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top predictions to show (default: 5)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto, cuda, cpu (default: auto)",
    )
    args = parser.parse_args()

    # Resolve device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load image
    image_path = Path(args.image)
    if not image_path.exists():
        logger.error("Image not found: %s", image_path)
        sys.exit(1)

    # Load model
    logger.info("Loading CLIP model: %s on %s", args.model, device)
    model, preprocess = clip.load(args.model, device=device)
    model.eval()

    # Determine class labels
    if args.labels:
        class_names = [label.strip() for label in args.labels.split(",")]
        logger.info("Using %d custom labels", len(class_names))
    else:
        class_names = IMAGENET_CLASSES
        logger.info("Using ImageNet 1000 classes")

    # Select templates
    if args.templates == "full":
        templates = IMAGENET_TEMPLATES_FULL
    else:
        templates = IMAGENET_TEMPLATES_OPTIMAL7
    logger.info("Using %d templates (%s)", len(templates), args.templates)

    # Build classifier
    zeroshot_weights = build_zeroshot_classifier(
        model=model,
        tokenizer=clip.tokenize,
        classnames=class_names,
        templates=templates,
        device=device,
    )

    # Preprocess and encode image
    logger.info("Classifying: %s", image_path)
    image = preprocess(Image.open(image_path)).unsqueeze(0).to(device)

    with torch.no_grad():
        image_features = model.encode_image(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logits = (100.0 * image_features @ zeroshot_weights).softmax(dim=-1)

    # Get top-k predictions
    values, indices = logits[0].topk(args.top_k)

    print(f"\nTop-{args.top_k} predictions for: {image_path.name}")
    print("-" * 50)
    for i, (prob, idx) in enumerate(zip(values, indices)):
        label = class_names[idx.item()]
        print(f"  {i + 1}. {label:<40s} {prob.item():.4f} ({prob.item() * 100:.1f}%)")
    print()


if __name__ == "__main__":
    main()

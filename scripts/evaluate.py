#!/usr/bin/env python3
"""
Prompt-Engineered Zero-Shot Classification with CLIP

Evaluates CLIP's zero-shot classification accuracy using ensembled prompt
templates. Multiple text prompts per class are encoded, averaged, and
normalized to form robust classifier weights, then evaluated against an
image classification benchmark.

Usage:
    python scripts/evaluate.py
    python scripts/evaluate.py --config config/default.yaml
    python scripts/evaluate.py --model ViT-L/14 --templates optimal7
    python scripts/evaluate.py --dataset cifar100 --batch-size 64
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

# Add project root to path
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))

import clip

from src.classifier.builder import build_zeroshot_classifier
from src.data.datasets import create_dataloader, get_dataset
from src.data.imagenet_classes import IMAGENET_CLASSES
from src.data.templates import IMAGENET_TEMPLATES_FULL, IMAGENET_TEMPLATES_OPTIMAL7
from src.evaluation.metrics import evaluate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def merge_args_with_config(args: argparse.Namespace, config: dict) -> dict:
    """Merge CLI arguments on top of config file defaults."""
    # Start with config
    merged = {
        "model_name": config.get("model", {}).get("name", "ViT-B/32"),
        "device": config.get("model", {}).get("device", "auto"),
        "dataset": config.get("dataset", {}).get("name", "imagenetv2"),
        "dataset_root": config.get("dataset", {}).get("root", "~/.cache/clip-eval"),
        "imagenet_root": config.get("dataset", {}).get("imagenet_root"),
        "custom_root": config.get("dataset", {}).get("custom_root"),
        "batch_size": config.get("dataloader", {}).get("batch_size", 32),
        "num_workers": config.get("dataloader", {}).get("num_workers", 2),
        "templates_preset": config.get("templates", {}).get("preset", "full"),
        "topk": tuple(config.get("evaluation", {}).get("topk", [1, 5])),
    }

    # Override with explicit CLI args
    if args.model is not None:
        merged["model_name"] = args.model
    if args.device is not None:
        merged["device"] = args.device
    if args.dataset is not None:
        merged["dataset"] = args.dataset
    if args.batch_size is not None:
        merged["batch_size"] = args.batch_size
    if args.num_workers is not None:
        merged["num_workers"] = args.num_workers
    if args.templates is not None:
        merged["templates_preset"] = args.templates
    if args.imagenet_root is not None:
        merged["imagenet_root"] = args.imagenet_root
    if args.custom_root is not None:
        merged["custom_root"] = args.custom_root

    return merged


def resolve_device(device_str: str) -> torch.device:
    """Resolve device string to torch.device."""
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def get_templates(preset: str):
    """Return the template list for the given preset name."""
    if preset == "full":
        return IMAGENET_TEMPLATES_FULL
    elif preset == "optimal7":
        return IMAGENET_TEMPLATES_OPTIMAL7
    else:
        raise ValueError(
            f"Unknown template preset: {preset!r}. Use 'full' or 'optimal7'."
        )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_project_root / "config" / "default.yaml"),
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="CLIP model name (e.g., ViT-B/32, ViT-L/14, RN50)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use: auto, cuda, cpu (default: auto)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["imagenetv2", "imagenet", "cifar100", "custom"],
        help="Evaluation dataset",
    )
    parser.add_argument(
        "--imagenet-root",
        type=str,
        default=None,
        help="Path to ILSVRC2012 ImageNet dataset",
    )
    parser.add_argument(
        "--custom-root",
        type=str,
        default=None,
        help="Path to custom ImageFolder dataset",
    )
    parser.add_argument(
        "--templates",
        type=str,
        default=None,
        choices=["full", "optimal7"],
        help="Template preset: full (80 templates) or optimal7 (best 7)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for image feature extraction",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
        help="Number of dataloader workers",
    )
    args = parser.parse_args()

    # Load config and merge with CLI args
    config = {}
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
        logger.info("Loaded config from %s", config_path)

    settings = merge_args_with_config(args, config)
    device = resolve_device(settings["device"])

    logger.info("=" * 60)
    logger.info("CLIP Prompt-Engineered Zero-Shot Classification")
    logger.info("=" * 60)
    logger.info("Model:     %s", settings["model_name"])
    logger.info("Device:    %s", device)
    logger.info("Dataset:   %s", settings["dataset"])
    logger.info("Templates: %s", settings["templates_preset"])
    logger.info("Batch size: %d", settings["batch_size"])
    logger.info("=" * 60)

    # Step 1: Load the CLIP model
    logger.info("Loading CLIP model: %s", settings["model_name"])
    model, preprocess = clip.load(settings["model_name"], device=device)
    model.eval()

    # Step 2: Load dataset and get class names
    logger.info("Loading dataset: %s", settings["dataset"])
    dataset, class_names = get_dataset(
        name=settings["dataset"],
        preprocess=preprocess,
        root=settings["dataset_root"],
        imagenet_root=settings["imagenet_root"],
        custom_root=settings["custom_root"],
    )
    loader = create_dataloader(
        dataset,
        batch_size=settings["batch_size"],
        num_workers=settings["num_workers"],
    )
    logger.info("Dataset loaded: %d images, %d classes", len(dataset), len(class_names))

    # Step 3: Get prompt templates
    templates = get_templates(settings["templates_preset"])
    logger.info("Using %d prompt templates (%s)", len(templates), settings["templates_preset"])

    # Step 4: Build zero-shot classifier weights
    zeroshot_weights = build_zeroshot_classifier(
        model=model,
        tokenizer=clip.tokenize,
        classnames=class_names,
        templates=templates,
        device=device,
    )

    # Step 5: Evaluate
    results = evaluate(
        model=model,
        loader=loader,
        zeroshot_weights=zeroshot_weights,
        device=device,
        topk=settings["topk"],
    )

    # Print final results
    logger.info("=" * 60)
    logger.info("RESULTS")
    logger.info("=" * 60)
    for metric, value in results.items():
        logger.info("  %s: %.2f%%", metric, value)
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    main()

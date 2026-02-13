"""
Dataset loading utilities for zero-shot classification evaluation.

Supports ImageNetV2 (publicly downloadable), standard ImageNet (ILSVRC2012),
CIFAR-100, and custom image folder datasets.
"""

import logging
import os
from typing import Callable, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


def get_dataset(
    name: str,
    preprocess: Callable,
    root: str = "~/.cache/clip-eval",
    imagenet_root: str = None,
    custom_root: str = None,
) -> Tuple[Dataset, list]:
    """
    Load an evaluation dataset with the given preprocessing transform.

    Args:
        name: Dataset identifier — one of ``"imagenetv2"``, ``"imagenet"``,
            ``"cifar100"``, or ``"custom"``.
        preprocess: Image preprocessing transform returned by ``clip.load()``.
        root: Root directory for dataset downloads.
        imagenet_root: Path to ILSVRC2012 dataset (required if name is ``"imagenet"``).
        custom_root: Path to a custom image folder (required if name is ``"custom"``).

    Returns:
        Tuple of ``(dataset, class_names)`` where ``class_names`` is a list
        of human-readable class labels.

    Raises:
        ValueError: If the dataset name is unrecognized or required paths are missing.
    """
    root = os.path.expanduser(root)

    if name == "imagenetv2":
        return _load_imagenetv2(preprocess)

    elif name == "imagenet":
        if imagenet_root is None:
            raise ValueError(
                "imagenet_root must be set when using the ImageNet dataset."
            )
        return _load_imagenet(imagenet_root, preprocess)

    elif name == "cifar100":
        return _load_cifar100(root, preprocess)

    elif name == "custom":
        if custom_root is None:
            raise ValueError(
                "custom_root must be set when using a custom dataset."
            )
        return _load_custom(custom_root, preprocess)

    else:
        raise ValueError(
            f"Unknown dataset: {name!r}. "
            "Supported: imagenetv2, imagenet, cifar100, custom"
        )


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    num_workers: int = 2,
) -> DataLoader:
    """Create a DataLoader for evaluation (no shuffling)."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )


def _load_imagenetv2(preprocess: Callable) -> Tuple[Dataset, list]:
    """Load ImageNetV2 matched-frequency dataset."""
    try:
        from imagenetv2_pytorch import ImageNetV2Dataset
    except ImportError:
        raise ImportError(
            "imagenetv2-pytorch is required for ImageNetV2 evaluation. "
            "Install it with: pip install git+https://github.com/modestyachts/ImageNetV2_pytorch"
        )

    logger.info("Loading ImageNetV2 (matched-frequency) dataset")
    dataset = ImageNetV2Dataset(transform=preprocess)

    # ImageNetV2 uses the same 1000 ImageNet classes
    from src.data.imagenet_classes import IMAGENET_CLASSES

    return dataset, IMAGENET_CLASSES


def _load_imagenet(
    imagenet_root: str,
    preprocess: Callable,
) -> Tuple[Dataset, list]:
    """Load ILSVRC2012 ImageNet validation set."""
    import torchvision.datasets as datasets

    logger.info("Loading ImageNet validation set from %s", imagenet_root)
    dataset = datasets.ImageNet(imagenet_root, split="val", transform=preprocess)

    from src.data.imagenet_classes import IMAGENET_CLASSES

    return dataset, IMAGENET_CLASSES


def _load_cifar100(root: str, preprocess: Callable) -> Tuple[Dataset, list]:
    """Load CIFAR-100 test set."""
    import torchvision.datasets as datasets

    logger.info("Loading CIFAR-100 test set")
    dataset = datasets.CIFAR100(
        root=root, download=True, train=False, transform=preprocess
    )
    class_names = dataset.classes
    return dataset, class_names


def _load_custom(custom_root: str, preprocess: Callable) -> Tuple[Dataset, list]:
    """Load a custom ImageFolder dataset."""
    import torchvision.datasets as datasets

    logger.info("Loading custom dataset from %s", custom_root)
    dataset = datasets.ImageFolder(custom_root, transform=preprocess)
    class_names = dataset.classes
    return dataset, class_names

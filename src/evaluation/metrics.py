"""
Evaluation metrics and loop for zero-shot classification.

Computes top-k accuracy by comparing cosine-similarity logits (scaled by 100)
against ground-truth labels across the full evaluation dataset.

Reference: Radford et al., 2021 — Table 9 and associated evaluation code.
"""

import logging
from typing import Dict, List, Tuple

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


def accuracy(
    output: torch.Tensor,
    target: torch.Tensor,
    topk: Tuple[int, ...] = (1,),
) -> List[float]:
    """
    Compute the number of correct top-k predictions for a batch.

    Args:
        output: Logits tensor of shape ``[batch_size, num_classes]``.
        target: Ground-truth class indices of shape ``[batch_size]``.
        topk: Tuple of k values to compute accuracy for.

    Returns:
        List of floats, one per k, counting the number of correct predictions
        (not yet divided by total — accumulate across batches first).
    """
    pred = output.topk(max(topk), dim=1, largest=True, sorted=True)[1].t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    return [
        float(correct[:k].reshape(-1).float().sum(0, keepdim=True).cpu().numpy())
        for k in topk
    ]


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    zeroshot_weights: torch.Tensor,
    device: torch.device,
    topk: Tuple[int, ...] = (1, 5),
) -> Dict[str, float]:
    """
    Run zero-shot evaluation over a dataset.

    Extracts image features from each batch, computes cosine-similarity logits
    against the classifier weight matrix, and accumulates top-k accuracy.

    Args:
        model: A loaded CLIP model with an ``encode_image`` method.
        loader: DataLoader yielding ``(images, targets)`` batches.
        zeroshot_weights: Classifier weight matrix of shape ``[embed_dim, N]``.
        device: Torch device for computation.
        topk: Tuple of k values for accuracy (default: top-1 and top-5).

    Returns:
        Dictionary mapping ``"top-{k}"`` to accuracy percentage for each k.
    """
    logger.info("Starting evaluation over %d batches", len(loader))

    counts = {k: 0.0 for k in topk}
    n = 0

    with torch.no_grad():
        for images, target in tqdm(loader, desc="Evaluating"):
            images = images.to(device)
            target = target.to(device)

            # Extract and normalize image features
            image_features = model.encode_image(images)
            image_features = image_features / image_features.norm(
                dim=-1, keepdim=True
            )

            # Compute logits as scaled cosine similarity
            logits = 100.0 * image_features @ zeroshot_weights

            # Accumulate top-k correct counts
            batch_acc = accuracy(logits, target, topk=topk)
            for i, k in enumerate(topk):
                counts[k] += batch_acc[i]

            n += images.size(0)

    results = {}
    for k in topk:
        pct = (counts[k] / n) * 100.0
        results[f"top-{k}"] = pct
        logger.info("Top-%d accuracy: %.2f%% (%d / %d)", k, pct, int(counts[k]), n)

    return results

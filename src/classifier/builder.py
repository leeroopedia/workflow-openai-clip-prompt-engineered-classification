"""
Build zero-shot classifier weights by ensembling prompt-template embeddings.

For each class, all templates are filled with the class name, encoded through CLIP's
text encoder, L2-normalized, averaged into a single vector, and re-normalized. The
resulting matrix of per-class weight vectors serves as a linear classifier over
CLIP image features.

Reference: Radford et al., 2021 — Section 3.1.4, "Prompt Engineering and Ensembling"
"""

import logging
from typing import List

import torch
from tqdm import tqdm

logger = logging.getLogger(__name__)


def build_zeroshot_classifier(
    model: torch.nn.Module,
    tokenizer,
    classnames: List[str],
    templates: List[str],
    device: torch.device,
) -> torch.Tensor:
    """
    Construct zero-shot classifier weights from class names and prompt templates.

    For each class name, generates `len(templates)` text prompts, encodes them
    through the CLIP text encoder, normalizes and averages the embeddings, then
    stacks the result into a weight matrix.

    Args:
        model: A loaded CLIP model with an `encode_text` method.
        tokenizer: The `clip.tokenize` function.
        classnames: List of N class label strings.
        templates: List of K prompt template strings, each containing `{}` as
            a placeholder for the class name.
        device: Torch device for computation.

    Returns:
        Tensor of shape ``[embed_dim, N]`` — L2-normalized classifier weight
        matrix where each column is the ensembled text embedding for one class.
    """
    logger.info(
        "Building zero-shot classifier: %d classes x %d templates",
        len(classnames),
        len(templates),
    )

    zeroshot_weights = []

    with torch.no_grad():
        for classname in tqdm(classnames, desc="Encoding class prompts"):
            # Generate all prompts for this class
            texts = [template.format(classname) for template in templates]
            tokens = tokenizer(texts).to(device)

            # Encode and normalize each template embedding
            class_embeddings = model.encode_text(tokens)
            class_embeddings = class_embeddings / class_embeddings.norm(
                dim=-1, keepdim=True
            )

            # Average across templates and re-normalize
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding = class_embedding / class_embedding.norm()

            zeroshot_weights.append(class_embedding)

        # Stack into [embed_dim, num_classes]
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(device)

    logger.info(
        "Classifier weight matrix shape: %s (embed_dim=%d, classes=%d)",
        list(zeroshot_weights.shape),
        zeroshot_weights.shape[0],
        zeroshot_weights.shape[1],
    )

    return zeroshot_weights

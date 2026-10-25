"""Define the CNN used for clothing classification and image similarity search.

The model learns from scratch on normalized Fashion-MNIST images. Training uses
the classification head; retrieval reuses the features before that head.
"""

import torch
from torch import nn
from torch.nn import functional as F


class FashionCNN(nn.Module):
    """Classify clothing images and expose learned features for retrieval.

    Inputs have shape ``(batch_size, 1, 28, 28)`` with pixels normalized to
    approximately [-1, 1]. Two convolution/pooling blocks feed a 128-unit
    feature layer and a ten-category classification head.

    Attributes:
        features: Convolution blocks and dense feature extraction layers.
        classifier: Dropout and a linear layer producing ten class logits.

    Call ``model(images)`` during classification and ``model.encode(images)``
    for search. Use ``model.eval()`` and disable gradients for inference.
    """

    def __init__(self) -> None:
        """Create two convolution blocks, an embedding layer, and a classifier."""
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 10))

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Extract normalized features for cosine similarity search.

        Args:
            images: Normalized image tensor shaped (N, 1, 28, 28).

        Returns:
            Tensor shaped (N, 128), with each nonzero feature vector scaled
            to unit length. A zero feature vector remains zero.
        """
        return F.normalize(self.features(images), p=2, dim=1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Compute category logits from a batch of normalized images.

        Args:
            images: Image tensor shaped (N, 1, 28, 28).

        Returns:
            Unnormalized scores shaped (N, 10). Pass these directly to
            cross-entropy loss; apply softmax only when displaying probabilities.
        """
        return self.classifier(self.features(images))

"""Handle Fashion-MNIST data, reproducible sampling, and upload preprocessing.

CLASSES follows the dataset's numeric label order. TRANSFORM converts grayscale
images to tensors and maps pixel values from [0, 1] to [-1, 1]. These utilities
keep training, evaluation, and dashboard inference consistent.
"""

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import Compose, Normalize, ToTensor

CLASSES = (
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot',
)
TRANSFORM = Compose([ToTensor(), Normalize((0.5,), (0.5,))])


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch; GPU results can still vary by hardware."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(name: str = 'auto') -> torch.device:
    """Select CUDA, Apple MPS, or CPU; explicit unavailable devices fail clearly."""
    if name == 'auto':
        name = (
            'cuda'
            if torch.cuda.is_available()
            else ('mps' if torch.backends.mps.is_available() else 'cpu')
        )
    if name == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is not available. Use --device cpu or auto.')
    if name == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is not available. Use --device cpu or auto.')
    return torch.device(name)


def load_dataset(root: Path, train: bool, download: bool = False) -> FashionMNIST:
    """Load an official Fashion-MNIST partition with the shared tensor transform.

    Args:
        root: Parent directory containing the FashionMNIST data folder.
        train: Select the original training partition if True, otherwise test.
        download: Allow Torchvision to fetch missing dataset files.

    Returns:
        Dataset yielding normalized image tensors and integer category labels.

    Raises:
        RuntimeError: Required files are missing or the download fails.
    """
    return FashionMNIST(root=str(root), train=train, download=download, transform=TRANSFORM)


def split_indices(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Make a stratified 90/10 split of the original training partition.

    Args:
        labels: One-dimensional category array for the training partition.
        seed: Random state controlling the repeatable split.

    Returns:
        Sorted, disjoint training and validation index arrays. The caller
        supplies training labels only; the official test set is kept separate.
    """
    train, validation = train_test_split(
        np.arange(len(labels)),
        test_size=0.1,
        random_state=seed,
        stratify=labels,
    )
    return np.sort(train), np.sort(validation)


def balanced_sample(indices: np.ndarray, labels: np.ndarray, limit: int, seed: int) -> np.ndarray:
    """Choose a reproducible subset while preserving approximate class proportions.

    Args:
        indices: Candidate indices into the dataset.
        labels: Labels for the entire dataset, indexed by the candidate IDs.
        limit: Maximum number of items to select.
        seed: Random state for stratified sampling.

    Returns:
        Sorted selected IDs, or an unchanged-order copy when all candidates fit.

    Raises:
        ValueError: The requested subset cannot support stratified sampling.
    """
    if limit >= len(indices):
        return indices.copy()
    selected, _ = train_test_split(
        indices,
        train_size=limit,
        random_state=seed,
        stratify=labels[indices],
    )
    return np.sort(selected)


def prepare_image(image: Image.Image, invert: bool = False) -> Image.Image:
    """Prepare a user image for the same input shape as Fashion-MNIST.

    Args:
        image: PIL image decoded from an upload.
        invert: Invert grayscale values for a light-background input.

    Returns:
        Orientation-corrected grayscale PIL image, resized with preserved aspect
        ratio and black padding to 28×28. Apply TRANSFORM before model inference.

    This function does not segment clothing or remove backgrounds from photos.
    """
    image = ImageOps.exif_transpose(image).convert('L')
    if invert:
        image = ImageOps.invert(image)
    return ImageOps.pad(image, (28, 28), method=Image.Resampling.LANCZOS, color=0)

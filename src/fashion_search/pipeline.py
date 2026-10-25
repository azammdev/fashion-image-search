"""Run the local training, indexing, and evaluation pipeline from the CLI.

The training stage selects a checkpoint by validation loss. Indexing embeds
training images only; evaluation uses the official test partition. Generated
weights, catalog arrays, and JSON reports live under the selected project root.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Subset

from fashion_search.data import (
    CLASSES,
    balanced_sample,
    choose_device,
    load_dataset,
    seed_everything,
    split_indices,
)
from fashion_search.model import FashionCNN
from fashion_search.search import normalize_rows, retrieval_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def write_json(path: Path, value: dict) -> None:
    """Persist readable JSON, creating the destination directory when necessary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def model_digest(path: Path) -> str:
    """Identify checkpoint bytes so a catalog cannot silently use different weights."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_model(root: Path, device: torch.device) -> tuple[FashionCNN, dict]:
    """Restore the CNN and checkpoint metadata from root/artifacts/model.pt.

    Args:
        root: Project directory containing generated artifacts.
        device: Device onto which model parameters should be moved.

    Returns:
        Evaluation-mode model and checkpoint dictionary, including the selected
        epoch, seed, validation loss, and training/validation index tensors.

    Loads tensor state with weights_only=True and maps stored weights to CPU
    before moving the model. Missing or incompatible artifacts raise an error.
    """
    checkpoint = torch.load(root / 'artifacts/model.pt', map_location='cpu', weights_only=True)
    model = FashionCNN().to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
    return model, checkpoint


def make_loader(dataset, indices: np.ndarray, batch_size: int, shuffle: bool = False) -> DataLoader:
    """Create a single-process loader suitable for laptops and Streamlit."""
    return DataLoader(Subset(dataset, indices.tolist()), batch_size=batch_size, shuffle=shuffle)


def run_epoch(model, loader, device, optimizer=None) -> tuple[float, float]:
    """Run a complete pass over the supplied image batches.

    Args:
        model: CNN to train or validate.
        loader: Nonempty iterable of image and integer-label batches.
        device: Device for input tensors and loss computation.
        optimizer: Optimizer for training; None selects validation mode.

    Returns:
        Sample-weighted mean cross-entropy loss and classification accuracy.

    Training enables dropout, backpropagates, and updates weights. Validation
    disables dropout and gradients. The model remains in the selected mode.
    """
    model.train(optimizer is not None)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = nn.functional.cross_entropy(logits, labels)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def train(root: Path, epochs: int, batch_size: int, seed: int, device: torch.device) -> None:
    """Train the CNN using a fixed training/validation split and persist the best epoch.

    Args:
        root: Project directory for data and artifacts.
        epochs: Number of training passes.
        batch_size: Images per training and validation batch.
        seed: Random seed for initialization, shuffling, and data splitting.
        device: Device used to train and validate the model.

    Downloads missing data, trains on 54,000 images, validates on 6,000, and
    overwrites artifacts/model.pt whenever validation loss improves. Writes
    per-epoch measurements to training.json and prints progress. Invalidates
    an existing gallery and evaluation because they belong to earlier weights.
    The official test partition is not used to select the checkpoint.
    """
    seed_everything(seed)
    dataset = load_dataset(root / 'data', train=True, download=True)
    train_ids, val_ids = split_indices(dataset.targets.numpy(), seed)
    train_loader = make_loader(dataset, train_ids, batch_size, shuffle=True)
    val_loader = make_loader(dataset, val_ids, batch_size)
    model = FashionCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_loss, history = float('inf'), []
    output = root / 'artifacts'
    output.mkdir(parents=True, exist_ok=True)
    # A new training run invalidates the previous catalog and its evaluation.
    for name in ('gallery.npz', 'evaluation.json'):
        (output / name).unlink(missing_ok=True)
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        train_loss, train_accuracy = run_epoch(model, train_loader, device, optimizer)
        val_loss, val_accuracy = run_epoch(model, val_loader, device)
        row = dict(
            epoch=epoch,
            train_loss=train_loss,
            train_accuracy=train_accuracy,
            val_loss=val_loss,
            val_accuracy=val_accuracy,
            seconds=time.perf_counter() - started,
        )
        history.append(row)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(
                {
                    'state_dict': {
                        key: value.detach().cpu() for key, value in model.state_dict().items()
                    },
                    'seed': seed,
                    'epoch': epoch,
                    'val_loss': val_loss,
                    'train_indices': torch.tensor(train_ids),
                    'validation_indices': torch.tensor(val_ids),
                },
                output / 'model.pt',
            )
        write_json(
            output / 'training.json',
            {
                'seed': seed,
                'device': str(device),
                'epochs_requested': epochs,
                'train_size': len(train_ids),
                'validation_size': len(val_ids),
                'history': history,
            },
        )
        print(json.dumps(row), flush=True)


@torch.inference_mode()
def embed(model, dataset, indices: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    """Encode a nonempty dataset subset without gradients.

    Args:
        model: CNN with an encode method; switched to evaluation mode here.
        dataset: Dataset yielding normalized image tensors and labels.
        indices: Image IDs defining both the subset and output row order.
        device: Device for model inference.
        batch_size: Maximum images encoded at once.

    Returns:
        CPU NumPy float32 matrix shaped (len(indices), 128).
    """
    model.eval()
    parts = [
        model.encode(images.to(device)).cpu().numpy()
        for images, _ in make_loader(dataset, indices, batch_size)
    ]
    return np.concatenate(parts).astype(np.float32)


def build_gallery(root: Path, size: int, device: torch.device) -> None:
    """Build a catalog from a stratified subset of the checkpoint's training IDs.

    Args:
        root: Project directory with a trained model and downloaded data.
        size: Maximum number of catalog images.
        device: Device used to extract embeddings.

    Writes artifacts/gallery.npz with embeddings, images, labels, original
    dataset IDs, and a checkpoint hash. Validation and test IDs are excluded.
    """
    model, checkpoint = read_model(root, device)
    dataset = load_dataset(root / 'data', train=True)
    ids = balanced_sample(
        checkpoint['train_indices'].numpy(), dataset.targets.numpy(), size, checkpoint['seed']
    )
    vectors = embed(model, dataset, ids, device)
    np.savez_compressed(
        root / 'artifacts/gallery.npz',
        embeddings=vectors,
        indices=ids,
        labels=dataset.targets.numpy()[ids],
        images=dataset.data.numpy()[ids],
        model_sha256=np.asarray(model_digest(root / 'artifacts/model.pt')),
    )
    print(f'Indexed {len(ids)} training images.', flush=True)


def load_gallery(root: Path) -> dict[str, np.ndarray]:
    """Load catalog arrays and verify that they belong to the current model.

    Args:
        root: Project directory containing model.pt and gallery.npz.

    Returns:
        Dictionary of image, label, embedding, ID, and checkpoint-hash arrays.

    Raises:
        ValueError: The saved catalog hash differs from the current checkpoint.
        OSError: A required artifact is missing or unreadable.

    NumPy pickle loading is disabled.
    """
    with np.load(root / 'artifacts/gallery.npz', allow_pickle=False) as archive:
        gallery = {key: archive[key] for key in archive.files}
    if gallery['model_sha256'].item() != model_digest(root / 'artifacts/model.pt'):
        raise ValueError('Catalog weights are stale. Run fashion-search index again.')
    return gallery


@torch.inference_mode()
def evaluate(root: Path, query_count: int, device: torch.device) -> dict:
    """Report held-out classification and compare two image search representations.

    Args:
        root: Project directory with model, catalog, and dataset files.
        query_count: Maximum number of stratified test queries for retrieval.
        device: Device used for classification and feature extraction.

    Returns:
        Report with classification metrics, confusion matrix, CNN and pixel
        retrieval metrics, query/catalog sizes, and checkpoint identity.

    Classification uses all 10,000 official test images. Retrieval methods use
    identical queries and catalog items. Saves artifacts/evaluation.json and
    prints summary metrics; it does not update or select model weights.
    """
    model, checkpoint = read_model(root, device)
    gallery = load_gallery(root)
    dataset = load_dataset(root / 'data', train=False, download=True)
    predictions = []
    for images, _ in make_loader(dataset, np.arange(len(dataset)), 256):
        predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
    labels = dataset.targets.numpy()
    ids = balanced_sample(np.arange(len(dataset)), labels, query_count, checkpoint['seed'])
    vectors = embed(model, dataset, ids, device)
    pixels = normalize_rows(dataset.data.numpy()[ids].reshape(len(ids), -1))
    gallery_pixels = normalize_rows(gallery['images'].reshape(len(gallery['images']), -1))
    report = {
        'model_sha256': model_digest(root / 'artifacts/model.pt'),
        'selected_epoch': checkpoint['epoch'],
        'test_size': len(dataset),
        'query_count': len(ids),
        'gallery_size': len(gallery['indices']),
        'classification': classification_report(
            labels, predictions, target_names=CLASSES, output_dict=True, zero_division=0
        ),
        'confusion_matrix': confusion_matrix(labels, predictions).tolist(),
        'cnn_retrieval': retrieval_metrics(
            vectors, labels[ids], gallery['embeddings'], gallery['labels']
        ),
        'pixel_retrieval': retrieval_metrics(
            pixels, labels[ids], gallery_pixels, gallery['labels']
        ),
        'relevance_definition': 'Same Fashion-MNIST category; not human-rated visual similarity.',
    }
    write_json(root / 'artifacts/evaluation.json', report)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    'selected_epoch',
                    'test_size',
                    'query_count',
                    'gallery_size',
                    'cnn_retrieval',
                    'pixel_retrieval',
                )
            },
            indent=2,
        ),
        flush=True,
    )
    print(f'Test classification accuracy: {report["classification"]["accuracy"]:.4f}', flush=True)
    return report


def main() -> None:
    """Parse CLI commands and run the requested local pipeline stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['download', 'train', 'index', 'evaluate', 'all'])
    parser.add_argument('--root', type=Path, default=PROJECT_ROOT)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--gallery-size', type=int, default=5000)
    parser.add_argument('--queries', type=int, default=1000)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or min(args.gallery_size, args.queries) < 10:
        parser.error(
            'epochs/batch-size must be positive; gallery-size/queries must be at least 10.'
        )
    torch.set_num_threads(4)
    device = choose_device(args.device)
    if args.command == 'download':
        for training in (True, False):
            load_dataset(args.root / 'data', train=training, download=True)
    if args.command in ('train', 'all'):
        train(args.root, args.epochs, args.batch_size, args.seed, device)
    if args.command in ('index', 'all'):
        build_gallery(args.root, args.gallery_size, device)
    if args.command in ('evaluate', 'all'):
        evaluate(args.root, args.queries, device)

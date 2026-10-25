"""Test the core learning and retrieval contracts using small synthetic inputs.

Checks cover weight updates, normalized embeddings, disjoint reproducible
splits, cosine ranking, hand-calculated retrieval metrics, and image conversion.
These tests require no dataset download or saved training artifacts.
"""

import numpy as np
import torch
from PIL import Image

from fashion_search.data import prepare_image, split_indices
from fashion_search.model import FashionCNN
from fashion_search.search import nearest, normalize_rows, retrieval_metrics


def test_model_learns_and_exposes_normalized_features():
    """Backpropagation updates convolution weights and embeddings have unit norm."""
    torch.manual_seed(42)
    model = FashionCNN()
    images = torch.randn(4, 1, 28, 28)
    before = model.features[0].weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters())
    logits = model(images)
    assert logits.shape == (4, 10)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 3])).backward()
    optimizer.step()
    assert not torch.equal(before, model.features[0].weight)
    model.eval()
    with torch.inference_mode():
        vectors = model.encode(images)
    assert vectors.shape == (4, 128)
    torch.testing.assert_close(vectors.norm(dim=1), torch.ones(4))


def test_split_is_disjoint_stratified_and_repeatable():
    """No image index is shared between training and validation."""
    labels = np.repeat(np.arange(10), 100)
    train, val = split_indices(labels, 42)
    assert len(train) == 900 and len(val) == 100
    assert not set(train) & set(val)
    assert len(set(train) | set(val)) == 1000
    assert np.array_equal(np.bincount(labels[val]), np.full(10, 10))
    assert np.array_equal(train, split_indices(labels, 42)[0])


def test_search_uses_cosine_not_vector_magnitude():
    """A long, less aligned vector must rank below a shorter aligned vector."""
    ids, scores = nearest(np.array([1, 0]), np.array([[1, 1], [0.1, 0], [-1, 0]]), 3)
    assert ids.tolist() == [1, 0, 2]
    np.testing.assert_allclose(scores, [1, 2**-0.5, -1], atol=1e-6)
    assert np.isfinite(normalize_rows(np.zeros((1, 3)))).all()


def test_retrieval_metric_definitions():
    """A hand-calculated ranking distinguishes precision from at-least-one hit rate."""
    result = retrieval_metrics(
        np.array([[1, 0], [0, 1]]),
        np.array([0, 2]),
        np.array([[1, 0], [0, 1]]),
        np.array([0, 1]),
        k=2,
    )
    assert result == {'precision@2': 0.25, 'hit_rate@2': 0.5}


def test_upload_preprocessing_preserves_shape_and_inverts():
    """White-background inputs can be inverted and converted to a padded grayscale square."""
    image = prepare_image(Image.new('RGB', (80, 40), color='white'), invert=True)
    assert image.mode == 'L' and image.size == (28, 28)
    assert np.asarray(image).max() == 0

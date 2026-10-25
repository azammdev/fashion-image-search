"""Rank image vectors with exact cosine search and evaluate category agreement.

NumPy performs the ranking locally without a vector database. The evaluation
uses category labels as a relevance proxy, rather than human style judgments.
"""

import numpy as np


def normalize_rows(values: np.ndarray) -> np.ndarray:
    """Convert an (N, D) matrix to float32 and normalize each row by its L2 norm.

    Returns an array of the same shape. A minimum denominator of 1e-12 avoids
    division by zero, so zero vectors remain finite and zero.
    """
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def nearest(query: np.ndarray, gallery: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Find the closest catalog vectors by cosine similarity.

    Args:
        query: One vector with D features.
        gallery: Matrix shaped (catalog_size, D).
        k: Maximum number of matches to return.

    Returns:
        Catalog row positions and their scores, ordered by descending score.
        Equal scores preserve catalog order. If k exceeds the catalog size,
        all rows are returned. Positions are not original dataset image IDs.

    Raises:
        ValueError: k is nonpositive, the catalog is empty, or dimensions disagree.
    """
    if k < 1 or len(gallery) == 0:
        raise ValueError('k and gallery size must be positive.')
    scores = normalize_rows(np.asarray(query).reshape(1, -1))[0] @ normalize_rows(gallery).T
    order = np.argsort(-scores, kind='stable')[:k]
    return order, scores[order]


def retrieval_metrics(
    queries: np.ndarray,
    query_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    k: int = 5,
) -> dict[str, float]:
    """Measure category precision and at-least-one-match rate for a query set.

    Args:
        queries: Nonempty (N, D) matrix of query vectors.
        query_labels: N category labels in query order.
        gallery: Nonempty (M, D) catalog matrix.
        gallery_labels: M category labels in catalog order.
        k: Number of nearest matches considered for each query.

    Returns:
        Dictionary with precision@k (mean fraction of returned items matching
        the query category) and hit_rate@k (fraction of queries with any match).
        If the catalog has fewer than k items, precision uses the returned size.
    """
    relevance = []
    for query, label in zip(queries, query_labels, strict=True):
        indices, _ = nearest(query, gallery, k)
        relevance.append(gallery_labels[indices] == label)
    hits = np.asarray(relevance)
    return {f'precision@{k}': float(hits.mean()), f'hit_rate@{k}': float(hits.any(axis=1).mean())}

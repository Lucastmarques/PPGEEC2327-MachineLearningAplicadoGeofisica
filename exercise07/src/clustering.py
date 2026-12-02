"""Lloyd/K-means do laboratório, vetorizado e com atribuição em blocos."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class KMeansResult:
    centers: np.ndarray
    labels: np.ndarray
    initial_centers: np.ndarray
    center_history: np.ndarray
    history: list
    inertia: float
    iterations: int
    converged: bool
    feature_scale: np.ndarray


def initialize_centers(shape, n_clusters):
    """Inicialização diagonal determinística: floor(n_vel/(K+1)), floor(nt/(K+1))."""
    nt, n_vel = shape
    if not isinstance(n_clusters, (int, np.integer)) or not 1 <= n_clusters < min(shape):
        raise ValueError("K deve ser inteiro positivo e menor que as dimensões do espectro.")
    step = np.array([n_vel // (n_clusters + 1), nt // (n_clusters + 1)])
    return np.arange(1, n_clusters + 1)[:, None] * step[None, :]


def assign_labels(points, centers, block_size=16384):
    """Empates ficam com o primeiro centro, como a comparação estrita do MATLAB."""
    labels = np.empty(len(points), dtype=np.int32)
    distances = np.empty(len(points), dtype=np.float64)
    for start in range(0, len(points), block_size):
        end = min(start + block_size, len(points))
        squared = cdist(points[start:end], centers, metric="sqeuclidean")
        nearest = squared.argmin(axis=1)
        labels[start:end] = nearest
        distances[start:end] = squared[np.arange(end - start), nearest]
    return labels, distances


def kmeans(points, shape, n_clusters=15, max_iter=15, tol=None, feature_scale=(1.0, 1.0)):
    """Executa as 15 atualizações originais ou usa tolerância opcional em índices escalados.

    Clusters vazios recebem centro (0,0), conservando central_temp/num_K do MATLAB.
    O resultado inclui uma atribuição final aos centros retornados. O histórico registra
    SSE antes e depois da média, além do deslocamento máximo dos centros.
    """
    points = np.asarray(points, dtype=np.float64)
    scale = np.asarray(feature_scale, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < n_clusters:
        raise ValueError("É necessário um conjunto N×2 com pelo menos K pontos.")
    if not np.isfinite(points).all() or scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Pontos devem ser finitos e escalas devem ser positivas e finitas.")
    if not isinstance(max_iter, (int, np.integer)) or max_iter < 1 or (tol is not None and tol < 0):
        raise ValueError("max_iter deve ser inteiro positivo e tol não negativa.")
    initial = initialize_centers(shape, n_clusters).astype(np.float64)
    transformed = points * scale
    centers = initial * scale
    history, snapshots = [], [initial.copy()]
    converged = False
    for iteration in range(1, max_iter + 1):
        labels, squared = assign_labels(transformed, centers)
        counts = np.bincount(labels, minlength=n_clusters)
        sums = np.column_stack([
            np.bincount(labels, weights=transformed[:, dim], minlength=n_clusters)
            for dim in range(2)
        ])
        updated = sums / np.maximum(counts[:, None], 1)
        shift = float(np.linalg.norm(updated - centers, axis=1).max())
        # Identidade de decomposição da soma de quadrados dentro de cada cluster.
        improvement = float(np.sum(counts * np.sum((updated - centers) ** 2, axis=1)))
        history.append({
            "iteration": iteration, "sse_before_update": float(squared.sum()),
            "sse_after_update": max(0.0, float(squared.sum()) - improvement),
            "max_center_shift": shift, "empty_clusters": int(np.sum(counts == 0)),
        })
        centers = updated
        snapshots.append(centers / scale)
        converged = shift <= (0.0 if tol is None else tol)
        if tol is not None and converged:
            break
    labels, squared = assign_labels(transformed, centers)
    return KMeansResult(centers / scale, labels, initial, np.stack(snapshots), history,
                        float(squared.sum()), iteration, converged, scale)


def sampled_silhouette(points, labels, sample_indices):
    """Silhueta Euclidiana do subconjunto fixo; clusters unitários recebem zero."""
    sample = np.asarray(points)[sample_indices]
    sample_labels = np.asarray(labels)[sample_indices]
    groups = np.unique(sample_labels)
    if len(groups) < 2 or len(groups) == len(sample):
        return float("nan")
    distances = cdist(sample, sample)
    values = np.zeros(len(sample))
    for group in groups:
        member = sample_labels == group
        count = member.sum()
        if count <= 1:
            continue
        a = distances[member][:, member].sum(axis=1) / (count - 1)
        b = np.min(np.column_stack([
            distances[member][:, sample_labels == other].mean(axis=1)
            for other in groups if other != group
        ]), axis=1)
        denominator = np.maximum(a, b)
        values[member] = np.divide(b - a, denominator, out=np.zeros_like(a), where=denominator > 0)
    return float(values.mean())

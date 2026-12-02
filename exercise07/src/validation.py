"""Verificações independentes das convenções e do núcleo numérico convertido."""

import numpy as np
from scipy.ndimage import median_filter

from clustering import assign_labels, initialize_centers, kmeans, sampled_silhouette
from data import coordinates, load_spectrum, physical_coordinates, threshold_mask


def run_checks(root):
    checks = []

    def record(name, observed, expected, atol=1e-10):
        np.testing.assert_allclose(observed, expected, rtol=0, atol=atol)
        checks.append({"verificação": name, "resultado": "OK"})

    # Percentil por interpolação explícita nas posições (i+0.5)/n.
    def percentile(values, q):
        values = np.sort(values)
        return np.interp(q / 100, (np.arange(len(values)) + .5) / len(values), values)

    array = np.arange(35, dtype=float).reshape(7, 5)
    mask, threshold = threshold_mask(array, 73)
    expected = percentile([percentile(column, 73) for column in array.T], 73)
    record("Percentil MATLAB por interpolação independente", threshold, expected)
    record("Seleção estrita acima do limiar", mask, array > expected)

    toy = np.array([[1., 9., 2.], [7., 8., 6.]])
    padded = np.pad(toy, 1)
    direct = np.array([[np.sort(padded[i:i+3, j:j+3].ravel())[4]
                       for j in range(toy.shape[1])] for i in range(toy.shape[0])])
    record("Mediana 3×3 com preenchimento zero", median_filter(toy, (3, 3), mode="constant"), direct)

    toy_mask = np.array([[1, 0, 1], [0, 1, 1]], dtype=bool)
    loop_points = [[x + 1, z + 1] for x in range(3) for z in range(2) if toy_mask[z, x]]
    record("Coordenadas base 1 e ordem dos laços MATLAB", coordinates(toy_mask), loop_points)
    record("Conversão dos extremos para unidades físicas", physical_coordinates([[1, 1], [381, 3521]]),
           [[1400, .001], [5200, 3.521]])

    shape, k, iterations = (30, 20), 3, 4
    points = np.array([[1., 1.], [2., 2.], [3., 3.], [2., 4.], [17., 27.], [18., 28.]])
    # Tradução literal dos laços, sem cdist/bincount.
    centers = np.array([[int(20 / (k + 1)) * i, int(30 / (k + 1)) * i]
                        for i in range(1, k + 1)], dtype=float)
    record("Inicialização diagonal", initialize_centers(shape, k), centers)
    for _ in range(iterations):
        sums, counts = np.zeros((k, 2)), np.zeros(k, dtype=int)
        for point in points:
            best, best_distance = 0, float("inf")
            for index in range(k):
                distance = float(sum((point[d] - centers[index, d]) ** 2 for d in range(2)))
                if distance < best_distance:
                    best, best_distance = index, distance
            sums[best] += point
            counts[best] += 1
        centers = sums / np.maximum(counts[:, None], 1)
    result = kmeans(points, shape, k, iterations)
    record("K-means vetorizado versus laços literais, incluindo grupo vazio", result.centers, centers)
    record("Empate atribuído ao primeiro centro", assign_labels(np.array([[1., 0.]]),
           np.array([[0., 0.], [2., 0.]]), block_size=1)[0], [0])
    labels, squared = assign_labels(points, centers, block_size=2)
    direct_distances = np.array([[sum((p[d] - c[d]) ** 2 for d in range(2))
                                 for c in centers] for p in points])
    record("Atribuição em blocos e SSE", squared, direct_distances.min(axis=1))
    record("Rótulos finais consistentes com os centros", labels, result.labels)
    record("Objetivo final por cálculo direto", result.inertia, squared.sum())

    sample = np.array([[0., 0.], [0., 1.], [10., 0.], [10., 1.]])
    b = (10 + np.sqrt(101)) / 2
    record("Silhueta em dois pares com solução analítica",
           sampled_silhouette(sample, np.array([0, 0, 1, 1]), np.arange(4)), (b - 1) / b)

    _, spectrum, _ = load_spectrum(root)
    points = coordinates(threshold_mask(spectrum)[0])
    first, second = kmeans(points, spectrum.shape), kmeans(points, spectrum.shape)
    record("Repetibilidade sobre o dado oficial", first.centers, second.centers, atol=0)
    objectives = np.array([row["sse_before_update"] for row in first.history] + [first.inertia])
    if np.any(np.diff(objectives) > 1e-6):
        raise AssertionError("O objetivo aumentou durante o K-means.")
    checks.append({"verificação": "Descida do objetivo sobre o dado oficial", "resultado": "OK"})
    return checks

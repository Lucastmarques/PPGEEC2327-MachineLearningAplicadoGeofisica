"""Experimentos, diagnósticos de picking e exportação reprodutível."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import matplotlib
import numpy as np
import pandas as pd
import scipy
from scipy.ndimage import map_coordinates

from clustering import kmeans, sampled_silhouette
from data import coordinates, load_spectrum, physical_coordinates, threshold_mask


@dataclass(frozen=True)
class ExperimentConfig:
    percentile: float = 90.0
    n_clusters: int = 15
    reference_max_iter: int = 15
    sweep_max_iter: int = 100
    tolerance: float = 1e-6
    cluster_counts: tuple = (5, 8, 10, 12, 15, 18, 20, 25, 30)
    silhouette_sample_size: int = 1500
    sample_seed: int = 2026


def ordered_centers(result):
    """Centros com pelo menos um ponto, ordenados por tempo para formar a curva."""
    counts = np.bincount(result.labels, minlength=len(result.centers))
    ids = np.flatnonzero(counts)
    ids = ids[np.argsort(result.centers[ids, 1], kind="stable")]
    return ids, result.centers[ids], counts[ids]


def picking_curve(result, nt):
    """Interpola entre centros ativos; não extrapola além do intervalo coberto."""
    _, centers, _ = ordered_centers(result)
    rows = np.arange(1, nt + 1, dtype=np.float64)
    # Empates exatos de tempo são combinados pela média das velocidades.
    times, inverse = np.unique(centers[:, 1], return_inverse=True)
    columns = np.bincount(inverse, weights=centers[:, 0]) / np.bincount(inverse)
    curve = np.interp(rows, times, columns, left=np.nan, right=np.nan)
    return rows, curve


def elbow_candidate(summary):
    """Maior distância abaixo da corda entre extremos de SSE/N normalizada."""
    rows = summary.sort_values("k")
    x, y = rows.k.to_numpy(), rows.sse_per_point.to_numpy()
    if len(x) < 3 or x[-1] == x[0] or y[0] <= y[-1]:
        raise ValueError("A grade não permite calcular o diagnóstico de cotovelo.")
    normalized_x = (x - x[0]) / (x[-1] - x[0])
    normalized_y = (y - y[-1]) / (y[0] - y[-1])
    distance = 1 - normalized_x - normalized_y
    return int(x[np.argmax(distance)])


class ExperimentSuite:
    def __init__(self, root, config=None):
        self.root = Path(root)
        self.config = config or ExperimentConfig()
        self.output = self.root / "original/results/main"
        self.output.mkdir(parents=True, exist_ok=True)
        self.raw, self.spectrum, self.metadata = load_spectrum(self.root)
        self.mask, self.threshold = threshold_mask(self.spectrum, self.config.percentile)
        self.points = coordinates(self.mask)
        rng = np.random.default_rng(self.config.sample_seed)
        self.sample_indices = np.sort(rng.choice(len(self.points),
            size=min(len(self.points), self.config.silhouette_sample_size), replace=False))
        self.results, self.metrics = {}, {}

    def run(self, name, n_clusters=None, use_threshold=True, max_iter=None, tol=None,
            silhouette=False, feature_scale=(1.0, 1.0)):
        points = self.points if use_threshold else coordinates(np.ones(self.spectrum.shape, dtype=bool))
        k = self.config.n_clusters if n_clusters is None else n_clusters
        budget = self.config.reference_max_iter if max_iter is None else max_iter
        start = perf_counter()
        result = kmeans(points, self.spectrum.shape, k, budget, tol, feature_scale)
        elapsed = perf_counter() - start
        self.results[name] = result
        _, centers, counts = ordered_centers(result)
        center_values = map_coordinates(self.spectrum, [centers[:, 1] - 1, centers[:, 0] - 1], order=1)
        rows, curve = picking_curve(result, len(self.spectrum))
        covered = np.isfinite(curve)
        curve_values = map_coordinates(self.spectrum, [rows[covered] - 1, curve[covered] - 1], order=1)
        score = sampled_silhouette(points * result.feature_scale, result.labels, self.sample_indices) if silhouette and use_threshold else np.nan
        row = {
            "experiment": name, "thresholded": use_threshold, "k": k,
            "n_points": len(points), "retained_fraction": len(points) / self.spectrum.size,
            "iterations": result.iterations, "converged": result.converged,
            "max_center_shift": result.history[-1]["max_center_shift"],
            "sse": result.inertia, "sse_per_point": result.inertia / len(points),
            "sample_silhouette": score, "nonempty_clusters": len(counts),
            "mean_spectrum_at_centers": float(center_values.mean()),
            "centers_above_threshold_fraction": float(np.mean(center_values > self.threshold)),
            "curve_time_coverage": float(covered.mean()),
            "mean_spectrum_on_curve": float(curve_values.mean()) if len(curve_values) else np.nan,
            "curve_above_threshold_fraction": float(np.mean(curve_values > self.threshold)) if len(curve_values) else np.nan,
            "fit_seconds": elapsed,
        }
        self.metrics[name] = row
        destination = self.output / name
        destination.mkdir(exist_ok=True)
        pd.DataFrame(result.history).to_csv(destination / "history.csv", index=False)
        pd.DataFrame({"cluster_id": ordered_centers(result)[0],
                      "velocity_m_s": physical_coordinates(centers)[:, 0],
                      "time_s": physical_coordinates(centers)[:, 1],
                      "n_points": counts, "spectrum_amplitude": center_values}).to_csv(destination / "picks.csv", index=False)
        np.savez_compressed(destination / "state.npz", centers=result.centers, labels=result.labels,
                            initial_centers=result.initial_centers, center_history=result.center_history,
                            feature_scale=result.feature_scale)
        (destination / "config.json").write_text(json.dumps({
            "n_clusters": k, "use_threshold": use_threshold, "max_iter": budget,
            "tol": tol, "feature_scale": list(feature_scale), "empty_policy": "zero",
        }, indent=2) + "\n")
        return result

    def run_sweep(self):
        for k in self.config.cluster_counts:
            self.run(f"k_{k:02d}", k, max_iter=self.config.sweep_max_iter,
                     tol=self.config.tolerance, silhouette=True)
        return self.sweep_summary

    @property
    def summary(self):
        return pd.DataFrame(list(self.metrics.values()))

    @property
    def sweep_summary(self):
        ids = [f"k_{k:02d}" for k in self.config.cluster_counts]
        return self.summary.set_index("experiment").loc[ids].reset_index()

    def export(self):
        self.summary.to_csv(self.output / "summary.csv", index=False)
        self.sweep_summary.to_csv(self.output / "k_sweep.csv", index=False)
        np.save(self.output / "silhouette_sample_indices.npy", self.sample_indices)
        source_hashes = {p.name: sha256(p.read_bytes()).hexdigest()
                         for p in sorted((self.root / "src").glob("*.py"))}
        settings = {"config": asdict(self.config), "data": self.metadata,
                    "threshold": self.threshold, "retained_points": len(self.points),
                    "source_sha256": source_hashes,
                    "versions": {"python": platform.python_version(), "numpy": np.__version__,
                                 "scipy": scipy.__version__, "pandas": pd.__version__,
                                 "matplotlib": matplotlib.__version__},
                    "selection": {"elbow_candidate": elbow_candidate(self.sweep_summary),
                        "silhouette_candidate": int(self.sweep_summary.loc[self.sweep_summary.sample_silhouette.idxmax(), "k"])}}
        (self.output / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n")
        return settings

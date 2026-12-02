"""Figuras do espectro e diagnósticos do K-means."""

import matplotlib.pyplot as plt
import numpy as np

from data import physical_coordinates
from experiments import ordered_centers


def spectrum_image(ax, spectrum, title):
    image = ax.imshow(spectrum, cmap="turbo", aspect="auto", interpolation="nearest",
                      extent=(1395, 5205, 3.5215, 0.0005), vmin=0, vmax=spectrum.max())
    ax.set(title=title, xlabel="Velocidade (m/s)", ylabel="Tempo (s)")
    return image


def draw_picks(ax, result, initial=False):
    _, centers, _ = ordered_centers(result)
    physical = physical_coordinates(centers)
    ax.plot(physical[:, 0], physical[:, 1], "k-", linewidth=1.5, label="Curva entre centros")
    ax.scatter(physical[:, 0], physical[:, 1], c="red", marker="*", s=55, label="Centros finais", zorder=4)
    if initial:
        initial_physical = physical_coordinates(result.initial_centers)
        ax.scatter(initial_physical[:, 0], initial_physical[:, 1], c="white", marker="+", s=40,
                   label="Centros iniciais", zorder=3)
    ax.legend(loc="upper right", fontsize=8)


def plot_preprocessing(suite):
    fig, axes = plt.subplots(1, 3, figsize=(13, 6), layout="constrained", sharey=True)
    # Mesma escala para comparar amplitudes antes/depois do filtro.
    for ax, image, title in zip(axes[:2], [suite.raw, suite.spectrum], ["Espectro bruto", "Mediana 3 × 3"]):
        displayed = spectrum_image(ax, image, title)
        displayed.set_clim(0, suite.raw.max())
    fig.colorbar(displayed, ax=axes[:2], label="Amplitude do espectro", shrink=.7)
    axes[2].imshow(suite.mask, cmap="gray_r", aspect="auto", interpolation="nearest",
                   extent=(1395, 5205, 3.5215, .0005), vmin=0, vmax=1)
    axes[2].set(title=f"Limiar duplo p{suite.config.percentile:g}: {suite.threshold:.5g}",
                xlabel="Velocidade (m/s)")
    return fig


def plot_picks(suite, names, titles=None, initial=False):
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 6), layout="constrained", squeeze=False, sharey=True)
    for i, name in enumerate(names):
        ax = axes[0, i]
        result = suite.results[name]
        title = titles[i] if titles else f"{name}: K = {len(result.centers)}"
        im = spectrum_image(ax, suite.spectrum, title)
        draw_picks(ax, result, initial=initial)
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Amplitude do espectro", shrink=.7)
    return fig


def plot_clusters(suite, names="reference", titles=None):
    """Mostra todos os pixels agrupados, respeitando a seleção de cada execução."""
    if isinstance(names, str):
        names = [names]
    max_clusters = max(len(suite.results[name].centers) for name in names)
    cmap = plt.get_cmap("tab20", max_clusters).copy()
    cmap.set_bad("white")
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6),
                             layout="constrained", squeeze=False, sharey=True)
    for i, name in enumerate(names):
        result = suite.results[name]
        thresholded = suite.metrics[name]["thresholded"]
        if thresholded:
            labels = np.full(suite.spectrum.shape, -1, dtype=np.int32)
            # A seleção percorre colunas primeiro, como coordinates(mask).
            labels.T[suite.mask.T] = result.labels
        else:
            labels = result.labels.reshape(suite.spectrum.shape, order="F")
        ax = axes[0, i]
        image = ax.imshow(np.ma.masked_less(labels, 0), cmap=cmap,
                          vmin=-.5, vmax=max_clusters - .5, aspect="auto",
                          interpolation="nearest", extent=(1395, 5205, 3.5215, .0005))
        draw_picks(ax, result)
        title = titles[i] if titles else f"Clusters {'com' if thresholded else 'sem'} limiar"
        ax.set(xlabel="Velocidade (m/s)", ylabel="Tempo (s)", title=title)
    fig.colorbar(image, ax=axes.ravel().tolist(), ticks=np.arange(max_clusters),
                 label="Grupo (base 0)", shrink=.8)
    return fig


def plot_convergence(suite, names):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for name in names:
        history = suite.results[name].history
        iterations = [row["iteration"] for row in history]
        axes[0].semilogy(iterations, [row["sse_before_update"] for row in history], label=name)
        # Piso somente gráfico para representar deslocamentos iguais a zero.
        axes[1].semilogy(iterations, [max(row["max_center_shift"], 1e-12) for row in history], label=name)
    axes[0].set(xlabel="Iteração", ylabel="Soma das distâncias quadráticas", title="Objetivo antes da média")
    axes[1].set(xlabel="Iteração", ylabel="Deslocamento máximo (índices)", title="Estabilidade dos centroides")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.25)
    return fig


def plot_k_sweep(summary, elbow, silhouette):
    rows = summary.sort_values("k")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    axes[0].plot(rows.k, rows.sse_per_point, "o-")
    axes[0].set(ylabel="SSE / número de pontos", title="Compactação dos grupos")
    axes[1].plot(rows.k, rows.sample_silhouette, "o-")
    axes[1].set(ylabel="Silhueta média na amostra", title="Separação geométrica")
    axes[2].plot(rows.k, rows.mean_spectrum_on_curve, "o-")
    axes[2].set(ylabel="Amplitude média na curva", title="Diagnóstico no espectro")
    for ax in axes:
        ax.axvline(elbow, color="gray", linestyle="--", label=f"Cotovelo: K={elbow}")
        ax.axvline(silhouette, color="tab:orange", linestyle=":", label=f"Silhueta: K={silhouette}")
        ax.set(xlabel="K")
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    return fig

"""EmotionAl - Steering Schedule Visualizer"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

logger = logging.getLogger(__name__)

EMOTION_COLORS = {
    "neutral":  "#6c757d",
    "happy":    "#f0ad4e",
    "sad":      "#5bc0de",
    "angry":    "#d9534f",
    "surprise": "#9b59b6",
    "fear":     "#2ecc71",
    "disgust":  "#e67e22",
}


def plot_steering_schedule(
    schedule: List[Dict],
    total_duration: float = None,
    title: str = "Emotion Steering Schedule",
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: Tuple = (14, 6),
) -> None:
    """Plot the temporal emotion steering schedule as a stacked area chart."""
    if not schedule:
        logger.warning("Empty schedule — nothing to plot.")
        return

    if total_duration is None:
        total_duration = max(seg["end"] for seg in schedule)

    all_emotions = set()
    for seg in schedule:
        all_emotions.update(seg.get("emotions", {}).keys())
    all_emotions = sorted(all_emotions)

    time_resolution = 0.01
    time_axis = np.arange(0, total_duration, time_resolution)
    n_points = len(time_axis)

    intensity_matrix = np.zeros((len(all_emotions), n_points))

    for seg in schedule:
        start_idx = int(seg["start"] / time_resolution)
        end_idx = min(int(seg["end"] / time_resolution), n_points)
        emotions = seg.get("emotions", {})
        alpha = seg.get("alpha", 1.0) or 1.0

        for emo_idx, emo_name in enumerate(all_emotions):
            weight = emotions.get(emo_name, 0.0)
            intensity_matrix[emo_idx, start_idx:end_idx] = weight * alpha

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=figsize, height_ratios=[3, 1],
        gridspec_kw={"hspace": 0.3},
    )
    fig.patch.set_facecolor("#1a1a2e")

    ax1.set_facecolor("#16213e")
    colors = [EMOTION_COLORS.get(e, "#ffffff") for e in all_emotions]

    ax1.stackplot(
        time_axis,
        intensity_matrix,
        labels=all_emotions,
        colors=colors,
        alpha=0.85,
    )

    ax1.set_xlabel("Time (seconds)", color="white", fontsize=11)
    ax1.set_ylabel("Emotion Intensity (α × weight)", color="white", fontsize=11)
    ax1.set_title(title, color="white", fontsize=14, fontweight="bold", pad=15)
    ax1.set_xlim(0, total_duration)
    ax1.tick_params(colors="white")
    ax1.spines["bottom"].set_color("#444")
    ax1.spines["left"].set_color("#444")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    legend = ax1.legend(
        loc="upper right", fancybox=True, framealpha=0.7,
        fontsize=9, edgecolor="#444",
    )
    legend.get_frame().set_facecolor("#0f3460")
    for text in legend.get_texts():
        text.set_color("white")

    ax2.set_facecolor("#16213e")

    for seg in schedule:
        start = seg["start"]
        end = seg["end"]
        alpha_val = seg.get("alpha", 1.0) or 1.0
        dominant = max(seg.get("emotions", {"neutral": 1}),
                       key=seg.get("emotions", {"neutral": 1}).get)
        color = EMOTION_COLORS.get(dominant, "#ffffff")

        ax2.barh(0, end - start, left=start, height=0.6,
                 color=color, alpha=0.8, edgecolor="#fff", linewidth=0.5)
        ax2.text(
            (start + end) / 2, 0,
            f"α={alpha_val:.1f}",
            ha="center", va="center", color="white",
            fontsize=8, fontweight="bold",
        )

    ax2.set_xlabel("Time (seconds)", color="white", fontsize=11)
    ax2.set_yticks([])
    ax2.set_xlim(0, total_duration)
    ax2.set_title("Segment Boundaries & Alpha Values", color="white", fontsize=11, pad=10)
    ax2.tick_params(colors="white")
    ax2.spines["bottom"].set_color("#444")
    ax2.spines["left"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        logger.info(f"Schedule plot saved to {save_path}")

    if show:
        plt.show()

    plt.close()


def plot_vector_comparison(
    vectors: Dict[str, "torch.Tensor"],
    title: str = "Emotion Vector Norms & Cosine Similarities",
    save_path: Optional[str] = None,
    show: bool = True,
) -> None:
    """Plot vector norms and pairwise cosine similarities."""
    import torch

    names = list(vectors.keys())
    n = len(names)

    norms = [vectors[name].norm().item() for name in names]

    cos_sim = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            vi = vectors[names[i]].float()
            vj = vectors[names[j]].float()
            cos_sim[i, j] = torch.nn.functional.cosine_similarity(
                vi.unsqueeze(0), vj.unsqueeze(0)
            ).item()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle(title, color="white", fontsize=14, fontweight="bold")

    ax1.set_facecolor("#16213e")
    colors = [EMOTION_COLORS.get(n, "#ffffff") for n in names]
    bars = ax1.bar(names, norms, color=colors, alpha=0.85, edgecolor="#fff")
    ax1.axhline(y=1.0, color="#e94560", linestyle="--", alpha=0.7,
                label="Unit norm (target)")
    ax1.set_ylabel("L2 Norm", color="white")
    ax1.set_title("Vector Norms", color="white", fontsize=11)
    ax1.tick_params(colors="white")
    ax1.legend(facecolor="#0f3460", edgecolor="#444", labelcolor="white", fontsize=9)

    ax2.set_facecolor("#16213e")
    im = ax2.imshow(cos_sim, cmap="RdYlBu_r", vmin=-1, vmax=1, aspect="auto")
    ax2.set_xticks(range(n))
    ax2.set_yticks(range(n))
    ax2.set_xticklabels(names, rotation=45, ha="right", color="white")
    ax2.set_yticklabels(names, color="white")
    ax2.set_title("Cosine Similarity", color="white", fontsize=11)

    for i in range(n):
        for j in range(n):
            ax2.text(j, i, f"{cos_sim[i,j]:.2f}",
                     ha="center", va="center", color="white", fontsize=9)

    cbar = plt.colorbar(im, ax=ax2)
    cbar.ax.tick_params(colors="white")

    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        logger.info(f"Vector comparison plot saved to {save_path}")

    if show:
        plt.show()

    plt.close()


def plot_latent_trajectory(
    hidden_states_over_time: "torch.Tensor",
    emotion_vectors: Optional[Dict[str, "torch.Tensor"]] = None,
    title: str = "Latent Trajectory (PCA Projection)",
    save_path: Optional[str] = None,
    show: bool = True,
    figsize: Tuple = (10, 8),
) -> None:
    """Plot a PCA-projected trajectory of hidden states through latent space."""
    import torch
    from sklearn.decomposition import PCA

    if isinstance(hidden_states_over_time, torch.Tensor):
        data = hidden_states_over_time.detach().cpu().float().numpy()
    else:
        data = np.array(hidden_states_over_time)

    T, D = data.shape
    logger.info(f"Trajectory: {T} steps, {D}-dim hidden states")

    extra_labels = []
    extra_points = None
    if emotion_vectors:
        extras = []
        for name, vec in emotion_vectors.items():
            v = vec.detach().cpu().float().numpy() if isinstance(vec, torch.Tensor) else np.array(vec)
            extras.append(v)
            extra_labels.append(name)
        extra_points = np.stack(extras)
        combined = np.vstack([data, extra_points])
    else:
        combined = data

    pca = PCA(n_components=2)
    projected = pca.fit_transform(combined)

    traj_2d = projected[:T]
    emo_2d = projected[T:] if extra_points is not None else None

    explained = pca.explained_variance_ratio_
    logger.info(f"PCA explained variance: PC1={explained[0]:.3f}, PC2={explained[1]:.3f}")

    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    time_colors = np.linspace(0, 1, T)
    scatter = ax.scatter(
        traj_2d[:, 0], traj_2d[:, 1],
        c=time_colors, cmap="plasma", s=30, alpha=0.85,
        zorder=3, edgecolors="none",
    )

    ax.plot(
        traj_2d[:, 0], traj_2d[:, 1],
        color="#ffffff", alpha=0.2, linewidth=1, zorder=2,
    )

    ax.scatter(*traj_2d[0], s=200, c="#2ecc71", marker="o",
               edgecolors="white", linewidths=2, zorder=5, label="Start")
    ax.scatter(*traj_2d[-1], s=200, c="#e94560", marker="s",
               edgecolors="white", linewidths=2, zorder=5, label="End")

    dx = traj_2d[-1, 0] - traj_2d[0, 0]
    dy = traj_2d[-1, 1] - traj_2d[0, 1]
    ax.annotate("", xy=traj_2d[-1], xytext=traj_2d[0],
                arrowprops=dict(arrowstyle="->", color="#e94560", lw=2, alpha=0.6))

    if emo_2d is not None:
        for i, name in enumerate(extra_labels):
            color = EMOTION_COLORS.get(name, "#ffffff")
            ax.scatter(
                emo_2d[i, 0], emo_2d[i, 1],
                s=300, c=color, marker="*",
                edgecolors="white", linewidths=1.5,
                zorder=6, label=f"{name} (ref)",
            )

    cbar = plt.colorbar(scatter, ax=ax, pad=0.02)
    cbar.set_label("Time Step (normalised)", color="white", fontsize=10)
    cbar.ax.tick_params(colors="white")

    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% var.)", color="white", fontsize=12)
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% var.)", color="white", fontsize=12)
    ax.set_title(title, color="white", fontsize=14, fontweight="bold", pad=15)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#444")

    legend = ax.legend(loc="upper left", fancybox=True, framealpha=0.7, fontsize=9, edgecolor="#444")
    legend.get_frame().set_facecolor("#0f3460")
    for text in legend.get_texts():
        text.set_color("white")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        logger.info(f"Trajectory plot saved to {save_path}")

    if show:
        plt.show()

    plt.close()

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _set_style() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")


def plot_training_history(train_history: Path, save_dir: Path) -> Path | None:
    if not train_history.exists():
        return None

    steps: list[int] = []
    total: list[float] = []
    mse: list[float] = []
    cos_loss: list[float] = []
    cos_recon: list[float] = []

    with train_history.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            steps.append(int(row.get("step", 0)))
            total.append(float(row.get("loss_total", 0.0)))
            mse.append(float(row.get("loss_mse", 0.0)))
            cos_loss.append(float(row.get("loss_cosine", 0.0)))
            cos_recon.append(float(row.get("cosine_recon_target", 0.0)))

    if not steps:
        return None

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.0), sharex=True)

    axes[0].plot(steps, total, label="total", linewidth=2.0)
    axes[0].plot(steps, mse, label="mse", linewidth=2.0)
    axes[0].plot(steps, cos_loss, label="cosine_loss", linewidth=2.0)
    axes[0].set_title("RSA Training Curves (from train_history.jsonl)")
    axes[0].set_ylabel("Loss")
    axes[0].legend(ncol=3)

    axes[1].plot(steps, cos_recon, color="#2ca02c", linewidth=2.0)
    axes[1].set_title("Cosine Similarity: reconstruction vs CLS target")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Cosine")
    axes[1].set_ylim(-1.05, 1.05)

    out = save_dir / "loss_curves_real.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_eval_summary_heatmap(test_report: Path, stress_report: Path, save_dir: Path) -> Path:
    """Small heatmap summarizing drift-related eval signals from JSON reports."""
    mean_drift = None
    f1 = None
    stress_cos = None

    if test_report.exists():
        tr = json.loads(test_report.read_text(encoding="utf-8"))
        mean_drift = float(tr.get("mean_drift", 0.0))
        metrics = tr.get("metrics", {}) if isinstance(tr.get("metrics", {}), dict) else {}
        f1 = float(metrics.get("f1", 0.0))

    if stress_report.exists():
        sr = json.loads(stress_report.read_text(encoding="utf-8"))
        m = sr.get("metrics", {}) if isinstance(sr.get("metrics", {}), dict) else {}
        stress_cos = float(m.get("stress_mean_cosine", 0.0))

    # If missing, fall back to neutral placeholders (still produces a chart file).
    mean_drift = 0.0 if mean_drift is None else mean_drift
    f1 = 0.0 if f1 is None else f1
    stress_cos = 0.0 if stress_cos is None else stress_cos

    # Normalize to a simple 0-100 scale for visualization.
    drift_pct = float(np.clip(mean_drift * 100.0, 0.0, 100.0))
    f1_pct = float(np.clip(f1 * 100.0, 0.0, 100.0))
    stress_pct = float(np.clip(((stress_cos + 1.0) / 2.0) * 100.0, 0.0, 100.0))

    mat = np.array([[drift_pct, f1_pct, stress_pct]], dtype=np.float32)
    labels = ["PAWS mean drift (x100)", "PAWS F1 (x100)", "Stress mean cosine (mapped)"]

    fig, ax = plt.subplots(figsize=(9.0, 3.2))
    im = ax.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=0.0, vmax=100.0)
    ax.set_title("Eval Summary Heatmap (from reports)")
    ax.set_yticks([0], ["Metrics"])
    ax.set_xticks(range(3), labels, rotation=12, ha="right")
    for j in range(3):
        ax.text(j, 0, f"{mat[0, j]:.1f}", ha="center", va="center", color="black")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Score (0-100)")

    out = save_dir / "eval_summary_heatmap.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def generate_anchor_projection_mock(save_dir: Path) -> Path:
    """Keep a lightweight mock projection for demos when no embeddings are provided."""
    rng = np.random.default_rng(7)
    intents = ["Coding Task", "Creative Writing", "Data Analysis"]
    centers = [
        rng.normal(0.0, 0.6, size=256),
        rng.normal(3.0, 0.6, size=256),
        rng.normal(-2.5, 0.6, size=256),
    ]

    all_vecs: list[np.ndarray] = []
    labels: list[str] = []
    samples_per_intent = 28
    for intent, center in zip(intents, centers):
        for _ in range(samples_per_intent):
            all_vecs.append(center + rng.normal(0.0, 0.45, size=256))
            labels.append(intent)

    vectors = np.vstack(all_vecs).astype(np.float32)

    try:
        import umap  # type: ignore

        reducer = umap.UMAP(n_components=2, random_state=42)
        points_2d = reducer.fit_transform(vectors)
    except Exception:
        from sklearn.manifold import TSNE

        tsne = TSNE(n_components=2, random_state=42, init="pca", learning_rate="auto")
        points_2d = tsne.fit_transform(vectors)

    fig, ax = plt.subplots(figsize=(7.8, 6.0))
    color_map = {
        "Coding Task": "#1f77b4",
        "Creative Writing": "#d62728",
        "Data Analysis": "#2ca02c",
    }

    for intent in intents:
        idx = [i for i, lb in enumerate(labels) if lb == intent]
        ax.scatter(
            points_2d[idx, 0],
            points_2d[idx, 1],
            s=32,
            alpha=0.82,
            label=intent,
            color=color_map[intent],
        )

    ax.set_title("2D Projection of Semantic Anchors by Intent (mock demo)")
    ax.set_xlabel("Projection Dimension 1")
    ax.set_ylabel("Projection Dimension 2")
    ax.legend(frameon=True)

    out = save_dir / "anchor_projection_tsne_umap.png"
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate RSA visualization charts.")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent),
        help="Directory to save generated plots.",
    )
    parser.add_argument("--train-history", type=str, default="data/train_history.jsonl")
    parser.add_argument("--test-report", type=str, default="data/test_report.json")
    parser.add_argument("--stress-report", type=str, default="data/stress_report.json")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _set_style()

    train_plot = plot_training_history(Path(args.train_history), out_dir)
    heatmap = plot_eval_summary_heatmap(Path(args.test_report), Path(args.stress_report), out_dir)
    projection = generate_anchor_projection_mock(out_dir)

    print("=" * 72)
    print("RSA Visualization Outputs")
    print("=" * 72)
    print(f"Train curves (real)    : {train_plot}")
    print(f"Eval heatmap (reports) : {heatmap}")
    print(f"Anchor projection      : {projection}")
    print("=" * 72)


if __name__ == "__main__":
    main()

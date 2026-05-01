from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from core.loss_metrics import SemanticAnchorLoss
from core.processor import RSALogic


def _select_paws_pairs(
    paws_csv_path: Path,
    max_pairs: int,
) -> list[tuple[str, str, int]]:
    pairs: list[tuple[str, str, int]] = []
    with paws_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if len(pairs) >= max_pairs:
                break
            label = int(row["label"])
            s1 = str(row["sentence1"]).strip()
            s2 = str(row["sentence2"]).strip()
            if not s1 or not s2:
                continue
            pairs.append((s1, s2, label))
    return pairs


def _sweep_thresholds(
    loss_fn: SemanticAnchorLoss,
    drift_scores: list[float],
    labels: list[int],
    thresholds: list[float],
) -> dict[str, float]:
    best_f1 = -1.0
    best: dict[str, float] = {}
    for t in thresholds:
        m = loss_fn.drift_precision_recall(drift_scores=drift_scores, labels=labels, threshold=float(t))
        prec = m["precision"]
        rec = m["recall"]
        f1 = 0.0 if (prec + rec) == 0 else (2 * prec * rec / (prec + rec))
        if f1 > best_f1:
            best_f1 = f1
            best = {**m, "f1": float(f1), "threshold": float(t)}
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="PAWS drift evaluation + Precision/Recall (uses trained checkpoint)")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--paws-csv", type=str, default="data/PAWS (Paraphrase Word Scrambling).csv")
    parser.add_argument("--max-pairs", type=int, default=2000)
    parser.add_argument("--drift-threshold", type=float, default=0.25, help="Used if --no-sweep")
    parser.add_argument("--no-sweep", action="store_true", help="Disable threshold sweep; use --drift-threshold only")
    parser.add_argument("--save-report", type=str, default="data/test_report.json")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    rsa = RSALogic.load_checkpoint(args.checkpoint)
    rsa.set_mode("eval")

    loss_fn = SemanticAnchorLoss()
    pairs = _select_paws_pairs(Path(args.paws_csv), max_pairs=args.max_pairs)
    if not pairs:
        raise RuntimeError("No PAWS pairs loaded. Check --paws-csv path.")

    drift_scores: list[float] = []
    labels: list[int] = []
    for s1, s2, label in pairs:
        a1 = rsa.create_anchor(s1)
        a2 = rsa.create_anchor(s2)
        drift_scores.append(loss_fn.drift_score(a1, a2))
        labels.append(int(label))

    if args.no_sweep:
        metrics = loss_fn.drift_precision_recall(
            drift_scores=drift_scores,
            labels=labels,
            threshold=float(args.drift_threshold),
        )
        prec = metrics["precision"]
        rec = metrics["recall"]
        f1 = 0.0 if (prec + rec) == 0 else (2 * prec * rec / (prec + rec))
        metrics = {**metrics, "f1": float(f1), "threshold": float(args.drift_threshold)}
    else:
        thresholds = [i / 100 for i in range(1, 60)]  # 0.01 .. 0.59
        metrics = _sweep_thresholds(loss_fn, drift_scores, labels, thresholds)

    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "paws_csv": str(Path(args.paws_csv).resolve()),
        "pairs_used": float(len(pairs)),
        "mean_drift": float(sum(drift_scores) / len(drift_scores)),
        "metrics": metrics,
    }

    out = Path(args.save_report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print("RSA Test Flow (PAWS)")
    print("=" * 72)
    print(f"pairs_used : {len(pairs)}")
    for k, v in metrics.items():
        print(f"{k:<14} {v:.6f}")
    print(f"Saved: {out.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()

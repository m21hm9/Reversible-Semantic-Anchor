from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Iterable

import torch
import torch.nn.functional as F

# Ensure project-root imports work for direct script execution.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.loss_metrics import SemanticAnchorLoss
from core.processor import RSALogic
from core.semantic_targets import ClsTargetEncoder
from data_loader import MultiSourceInstructionLoader


def _make_target_encoder(rsa: RSALogic) -> ClsTargetEncoder:
    return ClsTargetEncoder(model_name=rsa.backbone_model, device=str(rsa.device))


def evaluate_alpaca_mse(
    rsa: RSALogic,
    loader: MultiSourceInstructionLoader,
    max_batches: int = 10,
) -> dict[str, float]:
    """Training-flow style metric: anchor->reverse MSE on Alpaca instructions."""
    mse_values: list[float] = []
    sample_count = 0
    target_encoder = _make_target_encoder(rsa)

    for batch_idx, batch in enumerate(loader.iter_batches_by_label("alpaca")):
        if batch_idx >= max_batches:
            break
        texts = batch.instructions
        with torch.no_grad():
            target = target_encoder.encode(texts, max_length=rsa.max_seq_len)
            _, reconstructed = rsa.forward_reconstruction_from_texts(texts)
            mse = F.mse_loss(reconstructed, target).item()
            mse_values.append(float(mse))
            sample_count += len(texts)

    if not mse_values:
        return {"alpaca_samples": 0.0, "alpaca_mean_mse": 0.0}
    return {
        "alpaca_samples": float(sample_count),
        "alpaca_mean_mse": float(sum(mse_values) / len(mse_values)),
    }


def _select_paws_pairs(
    paws_csv_path: Path,
    positives: int = 2,
    negatives: int = 2,
) -> list[tuple[str, str, int]]:
    pairs: list[tuple[str, str, int]] = []
    pos_count = 0
    neg_count = 0
    with paws_csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = int(row["label"])
            s1 = str(row["sentence1"]).strip()
            s2 = str(row["sentence2"]).strip()
            if not s1 or not s2:
                continue

            if label == 1 and pos_count < positives:
                pairs.append((s1, s2, 1))
                pos_count += 1
            elif label == 0 and neg_count < negatives:
                pairs.append((s1, s2, 0))
                neg_count += 1

            if pos_count >= positives and neg_count >= negatives:
                break
    return pairs


def evaluate_paws_drift(
    rsa: RSALogic,
    loss_fn: SemanticAnchorLoss,
    paws_csv_path: Path,
    threshold: float = 0.25,
) -> dict[str, float]:
    """Compute drift_score on two synonym + two ambiguous pairs, then P/R."""
    pairs = _select_paws_pairs(paws_csv_path, positives=2, negatives=2)
    if len(pairs) < 4:
        return {"paws_pairs_used": float(len(pairs))}

    drift_scores: list[float] = []
    labels: list[int] = []

    for s1, s2, label in pairs:
        a1 = rsa.create_anchor(s1)
        a2 = rsa.create_anchor(s2)
        drift = loss_fn.drift_score(a1, a2)
        drift_scores.append(float(drift))
        labels.append(int(label))

    pr = loss_fn.drift_precision_recall(
        drift_scores=drift_scores,
        labels=labels,
        threshold=threshold,
    )
    metrics: dict[str, float] = {
        "paws_pairs_used": float(len(pairs)),
        "paws_mean_drift": float(sum(drift_scores) / len(drift_scores)),
        "paws_pair1_drift": float(drift_scores[0]),
        "paws_pair2_drift": float(drift_scores[1]),
        "paws_pair3_drift": float(drift_scores[2]),
        "paws_pair4_drift": float(drift_scores[3]),
    }
    metrics.update(pr)
    return metrics


def _step1_truncate(text: str, ratio: float = 0.45) -> str:
    tokens = text.split()
    if len(tokens) < 8:
        return text
    cut = max(4, int(len(tokens) * ratio))
    return " ".join(tokens[:cut])


def run_agent_chain_stress_test(
    rsa: RSALogic,
    loader: MultiSourceInstructionLoader,
    max_samples: int = 120,
    success_threshold: float = 0.70,
) -> dict[str, float]:
    """
    Stress test:
    Agent A completes step-1 state -> RSA anchor -> Agent B continues with hint.
    """
    tested = 0
    success = 0
    cosine_scores: list[float] = []
    hint = "Continue the remaining task faithfully and keep the same intent."
    target_encoder = _make_target_encoder(rsa)

    for batch in loader.iter_batches_by_label("agent-data"):
        for full_task in batch.instructions:
            if tested >= max_samples:
                break

            step1_state = _step1_truncate(full_task)
            agent_a_output = f"Step-1 done: {step1_state}"

            # RSA transfer: Agent A state compressed into anchor.
            with torch.no_grad():
                anchor = rsa.create_anchor(agent_a_output)
                reconstructed = rsa.reverse_anchor(anchor)

            # Agent B target intent approximated by full task + minimal hint.
            target_text = f"{full_task}\nHint: {hint}"
            with torch.no_grad():
                target_vec = target_encoder.encode([target_text], max_length=rsa.max_seq_len)
            cosine = F.cosine_similarity(reconstructed, target_vec, dim=-1).mean().item()
            cosine_scores.append(float(cosine))

            if cosine >= success_threshold:
                success += 1
            tested += 1
        if tested >= max_samples:
            break

    if tested == 0:
        return {"stress_samples": 0.0}

    return {
        "stress_samples": float(tested),
        "stress_success_threshold": float(success_threshold),
        "stress_success_rate": float(success / tested),
        "stress_mean_cosine": float(sum(cosine_scores) / len(cosine_scores)),
        "stress_min_cosine": float(min(cosine_scores)),
        "stress_max_cosine": float(max(cosine_scores)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RSA training/eval/stress flow")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--alpaca-batches", type=int, default=10)
    parser.add_argument("--paws-threshold", type=float, default=0.25)
    parser.add_argument("--stress-samples", type=int, default=120)
    parser.add_argument("--stress-threshold", type=float, default=0.70)
    parser.add_argument(
        "--paws-csv",
        type=str,
        default="data/PAWS (Paraphrase Word Scrambling).csv",
    )
    parser.add_argument(
        "--save-report",
        type=str,
        default="experiments/training_flow_report.json",
    )
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    rsa = RSALogic()
    loss_fn = SemanticAnchorLoss()
    loader = MultiSourceInstructionLoader(batch_size=args.batch_size)

    alpaca_metrics = evaluate_alpaca_mse(rsa, loader, max_batches=args.alpaca_batches)
    paws_metrics = evaluate_paws_drift(
        rsa=rsa,
        loss_fn=loss_fn,
        paws_csv_path=Path(args.paws_csv),
        threshold=args.paws_threshold,
    )
    stress_metrics = run_agent_chain_stress_test(
        rsa=rsa,
        loader=loader,
        max_samples=args.stress_samples,
        success_threshold=args.stress_threshold,
    )

    report = {
        "alpaca_train_flow": alpaca_metrics,
        "paws_drift_eval": paws_metrics,
        "agent_chain_stress_test": stress_metrics,
    }

    out = Path(args.save_report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 80)
    print("RSA Training/Eval/Stress Report")
    print("=" * 80)
    for section, metrics in report.items():
        print(f"[{section}]")
        for key, value in metrics.items():
            print(f"  {key:<34} {value:.6f}")
    print("-" * 80)
    print(f"Saved report to: {out.resolve()}")
    print("=" * 80)


if __name__ == "__main__":
    main()

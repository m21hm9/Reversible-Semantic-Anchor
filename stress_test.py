from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from core.processor import RSALogic
from data_loader import MultiSourceInstructionLoader
from experiments.training_flow_eval import run_agent_chain_stress_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Stress test Agent chain using agent-data + trained checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--stress-samples", type=int, default=120)
    parser.add_argument("--success-threshold", type=float, default=0.70)
    parser.add_argument("--save-report", type=str, default="data/stress_report.json")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    rsa = RSALogic.load_checkpoint(args.checkpoint)
    rsa.set_mode("eval")

    loader = MultiSourceInstructionLoader(batch_size=args.batch_size)
    metrics = run_agent_chain_stress_test(
        rsa=rsa,
        loader=loader,
        max_samples=args.stress_samples,
        success_threshold=args.success_threshold,
    )

    report = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "metrics": metrics,
    }

    out = Path(args.save_report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=" * 72)
    print("RSA Stress Test (Agent Data)")
    print("=" * 72)
    for k, v in metrics.items():
        print(f"{k:<30} {v:.6f}")
    print(f"Saved: {out.resolve()}")
    print("=" * 72)


if __name__ == "__main__":
    main()

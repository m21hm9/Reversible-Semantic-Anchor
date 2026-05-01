from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from core.processor import RSALogic
from models.decoder import RSADecoder
from models.encoder import RSAEncoder


DEFAULT_QUERY = "Translate the user's technical requirements into a project plan."


@dataclass
class ExperimentResult:
    name: str
    metrics: dict[str, float]


def _build_rsa(latent_dim: int) -> RSALogic:
    encoder = RSAEncoder(d_model=latent_dim)
    decoder = RSADecoder(latent_dim=latent_dim, output_dim=768)
    return RSALogic(encoder=encoder, decoder=decoder, latent_dim=latent_dim, token_dim=768)


def _intent_vector(rsa: RSALogic, text: str) -> torch.Tensor:
    token_ids, _ = rsa._tokenize(text)  # Internal helper for controlled experiments.
    with torch.no_grad():
        token_features = rsa.token_embedding(token_ids)  # (1, S, 768)
    return token_features.mean(dim=1)  # (1, 768)


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(F.cosine_similarity(a, b, dim=-1).mean().item())


def run_noise_injection(query: str, noise_ratio: float = 0.05) -> ExperimentResult:
    rsa = _build_rsa(latent_dim=256)
    anchor = rsa.create_anchor(query)
    original_sem = _intent_vector(rsa, query)
    reconstructed = rsa.reverse_anchor(anchor)
    baseline = rsa.verify_reversibility(original_sem, reconstructed)

    with torch.no_grad():
        sigma = anchor.std().clamp_min(1e-6)
        noisy_anchor = anchor + torch.randn_like(anchor) * sigma * noise_ratio
        noisy_reconstructed = rsa.reverse_anchor(noisy_anchor)
        noisy = rsa.verify_reversibility(original_sem, noisy_reconstructed)

    understands_intent = 1.0 if noisy["cosine_similarity"] >= 0.80 else 0.0
    return ExperimentResult(
        name="Noise Injection (5% Gaussian)",
        metrics={
            "baseline_cosine": baseline["cosine_similarity"],
            "baseline_fidelity": baseline["fidelity"],
            "noisy_cosine": noisy["cosine_similarity"],
            "noisy_fidelity": noisy["fidelity"],
            "cosine_drop": baseline["cosine_similarity"] - noisy["cosine_similarity"],
            "agent_still_understands_intent@0.80": understands_intent,
        },
    )


def run_bottleneck_analysis(query: str, dims: Iterable[int]) -> ExperimentResult:
    scores: dict[int, float] = {}
    for dim in dims:
        rsa = _build_rsa(latent_dim=dim)
        anchor = rsa.create_anchor(query)
        reconstructed = rsa.reverse_anchor(anchor)
        original_sem = _intent_vector(rsa, query)
        metrics = rsa.verify_reversibility(original_sem, reconstructed)
        scores[dim] = metrics["cosine_similarity"]

    ordered_dims = sorted(scores.keys())
    gains: dict[int, float] = {}
    elbow = float(ordered_dims[-1])
    for idx in range(1, len(ordered_dims)):
        prev_dim = ordered_dims[idx - 1]
        cur_dim = ordered_dims[idx]
        gain = scores[cur_dim] - scores[prev_dim]
        gains[cur_dim] = gain

    # "Elbow" heuristic: first dimension where gain < 0.01 and stays small.
    for idx in range(1, len(ordered_dims) - 1):
        cur_dim = ordered_dims[idx]
        next_dim = ordered_dims[idx + 1]
        if gains.get(cur_dim, 1.0) < 0.01 and gains.get(next_dim, 1.0) < 0.01:
            elbow = float(cur_dim)
            break

    result: dict[str, float] = {"elbow_dim": elbow}
    for dim in ordered_dims:
        result[f"cosine@{dim}"] = scores[dim]
    for dim, gain in gains.items():
        result[f"gain_to_{dim}"] = gain
    return ExperimentResult(name="Bottleneck Analysis", metrics=result)


def _mock_agent_a_output(model_name: str, user_query: str) -> str:
    if model_name.lower() == "gpt-4":
        return (
            "Project Plan Draft: "
            "1) Gather requirements, 2) Define milestones, 3) Assign owners, "
            f"4) Track risks. Input: {user_query}"
        )
    return f"AgentA({model_name}) response: {user_query}"


def _mock_agent_b_raw_text_understanding(model_name: str, text_from_a: str) -> str:
    if model_name.lower() == "llama-3":
        # Intentionally coarser compression to simulate transfer friction.
        return "Plan: requirements, timeline, owners, risk register."
    return text_from_a


def run_cross_model_transfer(query: str) -> ExperimentResult:
    rsa = _build_rsa(latent_dim=256)
    agent_a_text = _mock_agent_a_output("gpt-4", query)

    # RSA handoff: A text -> anchor -> B side recovered representation.
    rsa_anchor = rsa.create_anchor(agent_a_text)
    rsa_reconstructed = rsa.reverse_anchor(rsa_anchor)
    source_sem = _intent_vector(rsa, agent_a_text)
    rsa_metrics = rsa.verify_reversibility(source_sem, rsa_reconstructed)

    # Naive text handoff: A text -> raw text -> B interpretation.
    b_understood_text = _mock_agent_b_raw_text_understanding("llama-3", agent_a_text)
    with torch.no_grad():
        a_anchor_space = rsa.create_anchor(agent_a_text)
        b_anchor_space = rsa.create_anchor(b_understood_text)
    naive_transfer_cosine = _cosine(a_anchor_space, b_anchor_space)

    return ExperimentResult(
        name="Cross-Model Transfer (GPT-4 -> Llama-3)",
        metrics={
            "rsa_transfer_cosine": rsa_metrics["cosine_similarity"],
            "naive_text_transfer_cosine": naive_transfer_cosine,
            "rsa_advantage": rsa_metrics["cosine_similarity"] - naive_transfer_cosine,
            "rsa_holds_vs_naive": 1.0
            if rsa_metrics["cosine_similarity"] > naive_transfer_cosine
            else 0.0,
        },
    )


def _print_result(result: ExperimentResult) -> None:
    print("=" * 80)
    print(result.name)
    print("-" * 80)
    for key, value in result.metrics.items():
        print(f"{key:<40} {value:>12.6f}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="RSA research experiments")
    parser.add_argument(
        "--query",
        type=str,
        default=DEFAULT_QUERY,
        help="Input query for all experiments.",
    )
    args = parser.parse_args()

    torch.set_grad_enabled(False)

    experiments = [
        run_noise_injection(args.query, noise_ratio=0.05),
        run_bottleneck_analysis(args.query, dims=[64, 128, 256, 512]),
        run_cross_model_transfer(args.query),
    ]
    for exp in experiments:
        _print_result(exp)


if __name__ == "__main__":
    main()

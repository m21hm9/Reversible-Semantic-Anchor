"""
Path-level metrics for RSA intent-preservation research.

Compares:
1) RSA Path:         Agent A -> RSA Anchor -> Agent B
2) Naive Path:       Agent A -> Raw Text -> Agent B
3) Compression Path: Agent A -> Standard Text Summary -> Agent B

Research goal:
Show RSA preserves intent better than text-summary compression at the same
byte budget.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class SemanticAnchorLoss(nn.Module):
    """Composite loss and path-comparison utilities for RSA evaluation."""

    def __init__(
        self,
        alpha: float = 1.0,   # MSE weight
        beta: float = 1.5,    # cosine-intent weight
        gamma: float = 0.5,   # drift weight
        delta: float = 0.5,   # byte-size fairness penalty weight
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta

        self.mse_loss = nn.MSELoss()
        self.cosine_sim = nn.CosineSimilarity(dim=-1)

    @staticmethod
    def _to_2d(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 1:
            return tensor.unsqueeze(0)
        return tensor

    @staticmethod
    def _byte_size_from_text(text: str) -> int:
        return len(text.encode("utf-8"))

    @staticmethod
    def _byte_size_from_tensor(tensor: torch.Tensor) -> int:
        return tensor.nelement() * tensor.element_size()

    @staticmethod
    def _token_count(text: str) -> int:
        # Lightweight token proxy: whitespace token count.
        # If you later use a model tokenizer, replace this method.
        return max(1, len(text.strip().split()))

    @staticmethod
    def _simple_token_f1(reference: str, candidate: str) -> float:
        """Fallback overlap F1 when bert-score package is unavailable."""
        ref_tokens = reference.lower().split()
        cand_tokens = candidate.lower().split()
        if not ref_tokens or not cand_tokens:
            return 0.0

        from collections import Counter

        ref_counter = Counter(ref_tokens)
        cand_counter = Counter(cand_tokens)
        overlap = sum(min(ref_counter[t], cand_counter[t]) for t in ref_counter.keys())
        precision = overlap / max(len(cand_tokens), 1)
        recall = overlap / max(len(ref_tokens), 1)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def bertscore_similarity(
        self,
        reference_text: str,
        candidate_text: str,
        lang: str = "en",
        model_type: str = "microsoft/deberta-xlarge-mnli",
    ) -> float:
        """
        Compute BERTScore F1 for decoded text vs original text.

        Falls back to simple token-level F1 if bert-score is not installed.
        """
        try:
            from bert_score import score as bertscore_score  # type: ignore

            _, _, f1 = bertscore_score(
                cands=[candidate_text],
                refs=[reference_text],
                lang=lang,
                model_type=model_type,
                verbose=False,
            )
            return float(f1.mean().item())
        except Exception:
            return float(self._simple_token_f1(reference_text, candidate_text))

    def llm_as_judge_score(
        self,
        original_intent: str,
        reversed_intent: str,
        judge_fn: Callable[[str], float],
    ) -> float:
        """
        LLM-as-a-Judge semantic equivalence score in [1, 10].

        judge_fn should call a strong model (e.g. Claude 3.5 Sonnet) and return
        a numeric score. Input is a fully formatted prompt string.
        """
        prompt = (
            "You are an expert semantic evaluator.\n"
            "Rate semantic equivalence from 1 to 10 (10 means meaning-preserving).\n\n"
            f"[Original Intent]\n{original_intent}\n\n"
            f"[Reversed Intent]\n{reversed_intent}\n\n"
            "Return only a number in [1, 10]."
        )
        raw_score = float(judge_fn(prompt))
        return float(max(1.0, min(10.0, raw_score)))

    def token_efficiency_ratio(
        self,
        information_preserved: float,
        text: str,
    ) -> float:
        """Information Preserved / Token Count."""
        tokens = self._token_count(text)
        return float(information_preserved / max(tokens, 1))

    def drift_score(
        self,
        vec_a: torch.Tensor,
        vec_b: torch.Tensor,
    ) -> float:
        """Semantic drift score: 1 - cosine_similarity."""
        a = self._to_2d(vec_a)
        b = self._to_2d(vec_b)
        sim = self.cosine_sim(a, b).mean()
        return float((1.0 - sim).item())

    @staticmethod
    def classification_precision_recall(
        y_true: List[int],
        y_pred: List[int],
        positive_label: int = 1,
    ) -> Dict[str, float]:
        """Compute precision/recall (+support, tp/fp/fn) for binary labels."""
        if len(y_true) != len(y_pred):
            raise ValueError("y_true and y_pred must have the same length.")
        if len(y_true) == 0:
            return {
                "precision": 0.0,
                "recall": 0.0,
                "support": 0.0,
                "tp": 0.0,
                "fp": 0.0,
                "fn": 0.0,
            }

        tp = 0
        fp = 0
        fn = 0
        support = 0
        for t, p in zip(y_true, y_pred):
            if t == positive_label:
                support += 1
            if p == positive_label and t == positive_label:
                tp += 1
            elif p == positive_label and t != positive_label:
                fp += 1
            elif p != positive_label and t == positive_label:
                fn += 1

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        return {
            "precision": float(precision),
            "recall": float(recall),
            "support": float(support),
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
        }

    def drift_precision_recall(
        self,
        drift_scores: List[float],
        labels: List[int],
        threshold: float,
    ) -> Dict[str, float]:
        """
        Compute P/R for paraphrase detection from drift scores.

        Convention:
        - label 1 => semantically similar
        - lower drift means more similar
        - predict similar if drift <= threshold
        """
        if len(drift_scores) != len(labels):
            raise ValueError("drift_scores and labels must have the same length.")
        preds = [1 if score <= threshold else 0 for score in drift_scores]
        metrics = self.classification_precision_recall(labels, preds, positive_label=1)
        metrics["drift_threshold"] = float(threshold)
        return metrics

    def mse_reconstruction_loss(
        self,
        reconstructed: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        reconstructed = self._to_2d(reconstructed)
        target = self._to_2d(target)
        return self.mse_loss(reconstructed, target)

    def cosine_intent_loss(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        prediction = self._to_2d(prediction)
        target = self._to_2d(target)
        similarity = self.cosine_sim(prediction, target)
        return 1.0 - similarity.mean()

    def cumulative_drift_penalty(
        self,
        latent_chain: List[torch.Tensor],
        anchor: torch.Tensor,
    ) -> torch.Tensor:
        anchor = self._to_2d(anchor)
        if len(latent_chain) == 0:
            return torch.tensor(0.0, device=anchor.device)

        drift_total = torch.tensor(0.0, device=anchor.device)
        for step, latent in enumerate(latent_chain, start=1):
            latent = self._to_2d(latent)
            step_sim = self.cosine_sim(latent, anchor).mean()
            drift_total = drift_total + (1.0 - step_sim) * step

        n = len(latent_chain)
        return drift_total / (n * (n + 1) / 2)

    def fairness_penalty(
        self,
        rsa_anchor: torch.Tensor,
        summary_text: str,
    ) -> torch.Tensor:
        """Penalty if summary-byte budget differs from anchor-byte budget."""
        rsa_bytes = float(self._byte_size_from_tensor(rsa_anchor))
        summary_bytes = float(self._byte_size_from_text(summary_text))
        diff_ratio = abs(rsa_bytes - summary_bytes) / max(rsa_bytes, 1.0)
        return torch.tensor(diff_ratio, dtype=torch.float32, device=rsa_anchor.device)

    def path_intent_metrics(
        self,
        agent_a_intent: torch.Tensor,
        rsa_decoded: torch.Tensor,
        naive_decoded: torch.Tensor,
        summary_decoded: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute per-path intent-preservation metrics against Agent A intent."""
        agent_a_intent = self._to_2d(agent_a_intent)
        rsa_decoded = self._to_2d(rsa_decoded)
        naive_decoded = self._to_2d(naive_decoded)
        summary_decoded = self._to_2d(summary_decoded)

        rsa_cos = 1.0 - self.cosine_intent_loss(rsa_decoded, agent_a_intent)
        naive_cos = 1.0 - self.cosine_intent_loss(naive_decoded, agent_a_intent)
        summary_cos = 1.0 - self.cosine_intent_loss(summary_decoded, agent_a_intent)

        rsa_mse = self.mse_reconstruction_loss(rsa_decoded, agent_a_intent)
        naive_mse = self.mse_reconstruction_loss(naive_decoded, agent_a_intent)
        summary_mse = self.mse_reconstruction_loss(summary_decoded, agent_a_intent)

        return {
            "rsa_intent_similarity": float(rsa_cos.item()),
            "naive_intent_similarity": float(naive_cos.item()),
            "summary_intent_similarity": float(summary_cos.item()),
            "rsa_mse": float(rsa_mse.item()),
            "naive_mse": float(naive_mse.item()),
            "summary_mse": float(summary_mse.item()),
            "rsa_vs_summary_similarity_gain": float((rsa_cos - summary_cos).item()),
            "rsa_vs_naive_similarity_gain": float((rsa_cos - naive_cos).item()),
        }

    def compare_paths(
        self,
        agent_a_intent: torch.Tensor,
        rsa_anchor: torch.Tensor,
        rsa_decoded: torch.Tensor,
        naive_decoded: torch.Tensor,
        summary_decoded: torch.Tensor,
        summary_text: str,
        latent_chain: Optional[List[torch.Tensor]] = None,
        original_text: Optional[str] = None,
        rsa_decoded_text: Optional[str] = None,
        summary_decoded_text: Optional[str] = None,
        llm_judge_fn: Optional[Callable[[str], float]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Research-oriented comparison objective.

        Lower is better. Encourages:
        - high RSA intent fidelity
        - low cumulative drift
        - better RSA-vs-summary performance under equal byte budget
        """
        agent_a_intent = self._to_2d(agent_a_intent)
        rsa_decoded = self._to_2d(rsa_decoded)

        l_mse = self.mse_reconstruction_loss(rsa_decoded, agent_a_intent)
        l_cos = self.cosine_intent_loss(rsa_decoded, agent_a_intent)
        l_drift = (
            self.cumulative_drift_penalty(latent_chain, rsa_anchor)
            if latent_chain
            else torch.tensor(0.0, device=agent_a_intent.device)
        )
        l_fair = self.fairness_penalty(rsa_anchor, summary_text)

        # Primary training/eval objective centered on RSA path quality + fair sizing.
        total = self.alpha * l_mse + self.beta * l_cos + self.gamma * l_drift + self.delta * l_fair

        path_metrics = self.path_intent_metrics(
            agent_a_intent=agent_a_intent,
            rsa_decoded=rsa_decoded,
            naive_decoded=naive_decoded,
            summary_decoded=summary_decoded,
        )

        rsa_bytes = self._byte_size_from_tensor(rsa_anchor)
        summary_bytes = self._byte_size_from_text(summary_text)
        byte_ratio = summary_bytes / max(rsa_bytes, 1)

        metrics = {
            "loss_total": float(total.item()),
            "loss_rsa_mse": float(l_mse.item()),
            "loss_rsa_cosine": float(l_cos.item()),
            "loss_rsa_drift": float(l_drift.item()),
            "loss_size_fairness": float(l_fair.item()),
            "rsa_anchor_bytes": float(rsa_bytes),
            "summary_bytes": float(summary_bytes),
            "summary_to_rsa_byte_ratio": float(byte_ratio),
            **path_metrics,
        }

        # Advanced text-level semantic metrics.
        if original_text is not None and rsa_decoded_text is not None:
            rsa_bertscore = self.bertscore_similarity(
                reference_text=original_text,
                candidate_text=rsa_decoded_text,
            )
            metrics["rsa_bertscore_f1"] = rsa_bertscore
            metrics["rsa_token_efficiency_ratio"] = self.token_efficiency_ratio(
                information_preserved=rsa_bertscore,
                text=rsa_decoded_text,
            )

            if llm_judge_fn is not None:
                metrics["rsa_llm_judge_semantic_equivalence_1_to_10"] = self.llm_as_judge_score(
                    original_intent=original_text,
                    reversed_intent=rsa_decoded_text,
                    judge_fn=llm_judge_fn,
                )

        if original_text is not None and summary_decoded_text is not None:
            summary_bertscore = self.bertscore_similarity(
                reference_text=original_text,
                candidate_text=summary_decoded_text,
            )
            metrics["summary_bertscore_f1"] = summary_bertscore
            metrics["summary_token_efficiency_ratio"] = self.token_efficiency_ratio(
                information_preserved=summary_bertscore,
                text=summary_decoded_text,
            )

        return total, metrics

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Generator, Iterable, Sequence

import torch
from datasets import load_dataset

from core.processor import RSALogic


@dataclass
class InstructionBatch:
    """A training/eval batch ready for RSA encoder input."""

    instructions: list[str]
    source_labels: list[str]
    token_ids: torch.Tensor
    padding_mask: torch.Tensor
    encoder_inputs: torch.Tensor


class MultiSourceInstructionLoader:
    """Load, clean, and batch instructions from multiple Hugging Face datasets."""

    def __init__(
        self,
        batch_size: int = 32,
        min_tokens: int = 3,
        max_tokens: int = 128,
        split: str = "train",
        include_input_field: bool = True,
        rsa_logic: RSALogic | None = None,
        cache_dir: str | Path | None = None,
        dataset_ids: Sequence[str] | None = None,
    ) -> None:
        self.batch_size = batch_size
        self.min_tokens = min_tokens
        self.max_tokens = max_tokens
        self.include_input_field = include_input_field
        self.rsa_logic = rsa_logic or RSALogic()
        self.split = split
        self.dataset_ids = list(dataset_ids or ["tatsu-lab/alpaca", "arcee-ai/agent-data"])
        self.dataset_label_map = {
            "tatsu-lab/alpaca": "alpaca",
            "arcee-ai/agent-data": "agent-data",
        }

        # Force dataset cache into project-local ./data folder by default.
        project_root = Path(__file__).resolve().parent
        data_dir = project_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)

        self.cache_dir = Path(cache_dir) if cache_dir is not None else data_dir / "hf_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        hf_home = data_dir / "hf_home"
        hf_home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_home))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
        os.environ.setdefault("HF_DATASETS_CACHE", str(self.cache_dir))

        self.datasets: list[tuple[str, Iterable[dict]]] = []
        for ds_id in self.dataset_ids:
            ds = load_dataset(
                ds_id,
                split=split,
                cache_dir=str(self.cache_dir),
            )
            self.datasets.append((ds_id, ds))

    @staticmethod
    def _token_count(text: str) -> int:
        return len(text.strip().split())

    def _build_instruction(self, row: dict) -> str:
        # Handle chat-style schema used by arcee-ai/agent-data.
        conversations = row.get("conversations")
        if isinstance(conversations, list):
            human_turns: list[str] = []
            for turn in conversations:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("from", "")).strip().lower()
                value = str(turn.get("value", "")).strip()
                if value and role in {"human", "user"}:
                    human_turns.append(value)
            if human_turns:
                return human_turns[0]

        instruction = str(row.get("instruction", "")).strip()
        if not self.include_input_field:
            if instruction:
                return instruction

        extra_input = str(row.get("input", "")).strip()
        if instruction and extra_input:
            return f"{instruction}\n\nContext:\n{extra_input}"
        if instruction:
            return instruction

        # Fallback for other dataset schemas (e.g. agent-data variants).
        fallback_keys = [
            "prompt",
            "question",
            "query",
            "text",
            "task",
            "context",
        ]
        for key in fallback_keys:
            value = str(row.get(key, "")).strip()
            if value:
                return value

        # Last resort: join available string fields.
        parts: list[str] = []
        for _, value in row.items():
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        return "\n".join(parts)

    def _is_valid_instruction(self, text: str) -> bool:
        if not text or not text.strip():
            return False
        n_tokens = self._token_count(text)
        return self.min_tokens <= n_tokens <= self.max_tokens

    def iter_clean_instructions(self) -> Iterable[str]:
        """Yield cleaned instructions from all configured datasets."""
        for _, dataset in self.datasets:
            for row in dataset:
                text = self._build_instruction(row)
                if self._is_valid_instruction(text):
                    yield text

    def iter_labeled_instructions(self) -> Iterable[tuple[str, str]]:
        """Yield (label, instruction) to keep alpaca and agent-data separated."""
        for ds_id, dataset in self.datasets:
            label = self.dataset_label_map.get(ds_id, ds_id)
            for row in dataset:
                text = self._build_instruction(row)
                if self._is_valid_instruction(text):
                    yield label, text

    def _to_encoder_tensors(
        self,
        instructions: list[str],
        source_labels: list[str],
    ) -> InstructionBatch:
        """Convert instructions to padded tensors and projected encoder inputs."""
        token_tensors: list[torch.Tensor] = []
        for text in instructions:
            token_ids, _ = self.rsa_logic._tokenize(text)  # (1, S), internal tokenizer reuse
            token_tensors.append(token_ids.squeeze(0))

        max_len = max(t.shape[0] for t in token_tensors)
        batch_size = len(token_tensors)
        device = self.rsa_logic.device

        token_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
        padding_mask = torch.ones((batch_size, max_len), dtype=torch.bool, device=device)

        for i, ids in enumerate(token_tensors):
            seq_len = ids.shape[0]
            token_ids[i, :seq_len] = ids.to(device)
            padding_mask[i, :seq_len] = False

        with torch.no_grad():
            token_features = self.rsa_logic.token_embedding(token_ids)  # (B, S, token_dim)
            encoder_inputs = self.rsa_logic.input_projector(token_features)  # (B, S, latent_dim)

        return InstructionBatch(
            instructions=instructions,
            source_labels=source_labels,
            token_ids=token_ids,
            padding_mask=padding_mask,
            encoder_inputs=encoder_inputs,
        )

    def iter_instruction_batches(self) -> Generator[InstructionBatch, None, None]:
        """
        Yield batches of 32 (or configured batch_size) cleaned instructions.

        Each batch includes tensors directly consumable by RSAEncoder:
        - encoder_inputs: (B, S, latent_dim)
        - padding_mask : (B, S) where True means padded position
        """
        buffer: list[str] = []
        label_buffer: list[str] = []
        for label, instruction in self.iter_labeled_instructions():
            buffer.append(instruction)
            label_buffer.append(label)
            if len(buffer) == self.batch_size:
                yield self._to_encoder_tensors(buffer, label_buffer)
                buffer = []
                label_buffer = []

        if buffer:
            yield self._to_encoder_tensors(buffer, label_buffer)

    def iter_batches_by_label(self, label: str) -> Generator[InstructionBatch, None, None]:
        """Yield batches from only one dataset label ('alpaca' or 'agent-data')."""
        target = label.strip().lower()
        buffer: list[str] = []
        label_buffer: list[str] = []
        for row_label, instruction in self.iter_labeled_instructions():
            if row_label.lower() != target:
                continue
            buffer.append(instruction)
            label_buffer.append(row_label)
            if len(buffer) == self.batch_size:
                yield self._to_encoder_tensors(buffer, label_buffer)
                buffer = []
                label_buffer = []

        if buffer:
            yield self._to_encoder_tensors(buffer, label_buffer)

    def export_clean_instructions_separately(
        self,
        output_dir: str | Path | None = None,
        max_per_dataset: int | None = 5000,
        print_every: int = 1000,
    ) -> dict[str, Path]:
        """Export separate JSONL files for alpaca and agent-data.

        Notes:
        - `agent-data` is large; by default we export only the first N examples per dataset.
        - Set `max_per_dataset=None` to export the full dataset (can take a while).
        """
        base_dir = (
            Path(output_dir)
            if output_dir is not None
            else (Path(__file__).resolve().parent / "data")
        )
        base_dir.mkdir(parents=True, exist_ok=True)

        outputs = {
            "alpaca": base_dir / f"alpaca_clean_{self.split}.jsonl",
            "agent-data": base_dir / f"agent_data_clean_{self.split}.jsonl",
        }
        handles = {k: v.open("w", encoding="utf-8") for k, v in outputs.items()}
        written = {k: 0 for k in outputs.keys()}
        try:
            for label, instruction in self.iter_labeled_instructions():
                if label in handles:
                    handles[label].write(
                        json.dumps({"instruction": instruction, "source": label}, ensure_ascii=False) + "\n"
                    )
                    written[label] += 1
                    if print_every and written[label] % print_every == 0:
                        print(f"[export] {label}: wrote {written[label]} examples...")

                    if max_per_dataset is not None and written[label] >= max_per_dataset:
                        # stop writing further for this label
                        handles[label].flush()
                        handles[label].close()
                        del handles[label]
                        if len(handles) == 0:
                            break
        finally:
            for h in handles.values():
                h.close()

        return outputs


AlpacaInstructionLoader = MultiSourceInstructionLoader


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preview and optionally export RSA datasets.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--export-max-per-dataset",
        type=int,
        default=5000,
        help="How many cleaned examples to export per dataset (default: 5000). "
        "Use 0 to disable export, or -1 to export full datasets.",
    )
    args = parser.parse_args()

    loader = MultiSourceInstructionLoader(batch_size=args.batch_size)
    first_batch = next(loader.iter_instruction_batches())
    print("=" * 72)
    print("Multi-source RSA Batch Preview")
    print("=" * 72)
    print(f"Datasets         : {', '.join(loader.dataset_ids)}")
    print(f"Batch size       : {len(first_batch.instructions)}")
    print(f"Batch labels     : {sorted(set(first_batch.source_labels))}")
    print(f"token_ids shape  : {tuple(first_batch.token_ids.shape)}")
    print(f"padding_mask     : {tuple(first_batch.padding_mask.shape)}")
    print(f"encoder_inputs   : {tuple(first_batch.encoder_inputs.shape)}")
    print(f"dataset cache dir: {loader.cache_dir}")
    print(f"Sample instruction:\n{first_batch.instructions[0][:240]}")
    if args.export_max_per_dataset == 0:
        print("Export disabled. (use --export-max-per-dataset N)")
    else:
        max_per = None if args.export_max_per_dataset < 0 else args.export_max_per_dataset
        sep = loader.export_clean_instructions_separately(max_per_dataset=max_per, print_every=1000)
        print(f"alpaca jsonl     : {sep['alpaca']}")
        print(f"agent-data jsonl : {sep['agent-data']}")
    print("=" * 72)

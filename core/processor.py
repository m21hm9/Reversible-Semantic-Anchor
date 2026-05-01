from __future__ import annotations

from typing import Any, Iterable

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from langchain_core.messages import HumanMessage
from models.decoder import RSADecoder
from models.encoder import RSAEncoder
from transformers import AutoModel, AutoTokenizer


class RSALogic:
    """Orchestrates PyTorch RSA models and LangGraph agent state handoff."""

    def __init__(
        self,
        encoder: RSAEncoder | None = None,
        decoder: RSADecoder | None = None,
        *,
        token_dim: int = 768,
        latent_dim: int = 256,
        vocab_size: int = 10000,
        max_seq_len: int = 128,
        device: str | None = None,
        backbone_model: str = "roberta-base",
    ) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.max_seq_len = max_seq_len
        self.vocab_size = vocab_size
        self.token_dim = token_dim
        self.latent_dim = latent_dim
        self.backbone_model = backbone_model

        # Keep HF caches inside ./data by default (Windows-friendly).
        project_root = Path(__file__).resolve().parents[1]
        data_dir = project_root / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        hf_home = data_dir / "hf_home"
        hf_home.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_home))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_home / "hub"))
        os.environ.setdefault("HF_DATASETS_CACHE", str(data_dir / "hf_cache"))

        self.encoder = (encoder or RSAEncoder(d_model=latent_dim, max_seq_len=max_seq_len)).to(
            self.device
        )
        self.decoder = (decoder or RSADecoder(latent_dim=latent_dim, output_dim=token_dim)).to(
            self.device
        )

        # Legacy mock tokenizer path (kept for backwards compatibility / quick demos).
        self.token_embedding = nn.Embedding(vocab_size, token_dim).to(self.device)
        self.input_projector = nn.Linear(token_dim, self.encoder.d_model).to(self.device)

        # Real training path: frozen HF backbone token representations -> trainable projection.
        self.tokenizer = AutoTokenizer.from_pretrained(backbone_model)
        self.backbone = AutoModel.from_pretrained(backbone_model).to(self.device)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

        hidden = int(self.backbone.config.hidden_size)
        if hidden != token_dim:
            raise ValueError(
                f"Backbone hidden_size ({hidden}) must match token_dim ({token_dim}) "
                "for this RSADecoder configuration."
            )

        self.roberta_proj = nn.Linear(hidden, self.encoder.d_model).to(self.device)

        # Freeze legacy mock path + frozen backbone; train encoder/decoder + projection bridge.
        for module in (self.token_embedding, self.input_projector):
            for p in module.parameters():
                p.requires_grad_(False)
        for p in self.roberta_proj.parameters():
            p.requires_grad_(True)

        self.set_mode("eval")

    def set_mode(self, mode: str) -> None:
        mode = mode.lower().strip()
        if mode not in {"train", "eval"}:
            raise ValueError("mode must be 'train' or 'eval'")

        if mode == "train":
            self.encoder.train()
            self.decoder.train()
        else:
            self.encoder.eval()
            self.decoder.eval()

    def trainable_parameters(self) -> Iterable[torch.nn.Parameter]:
        return (
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.roberta_proj.parameters())
        )

    def _tokenize(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Whitespace tokenizer with deterministic hashing into token ids."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text must be a non-empty string.")

        tokens = text.strip().split()
        token_ids = [abs(hash(tok.lower())) % self.vocab_size for tok in tokens][: self.max_seq_len]
        if not token_ids:
            token_ids = [0]

        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)  # (1, S)
        padding_mask = torch.zeros((1, ids.shape[1]), dtype=torch.bool, device=self.device)
        return ids, padding_mask

    def prepare_encoder_inputs_from_texts(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Create encoder inputs from raw texts using a frozen HF backbone."""
        if not texts:
            raise ValueError("texts must be non-empty.")

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_seq_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device).bool()

        # HF attention_mask: 1 = real token, 0 = pad
        # RSAEncoder expects src_key_padding_mask: True = pad
        padding_mask = ~attention_mask

        with torch.no_grad():
            outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
            token_h = outputs.last_hidden_state  # (B, S, hidden)

        encoder_inputs = self.roberta_proj(token_h)  # (B, S, latent_dim)
        return encoder_inputs, padding_mask

    def encode_anchor_from_inputs(
        self,
        encoder_inputs: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Encode projected token features into a semantic anchor."""
        return self.encoder(encoder_inputs, src_key_padding_mask=padding_mask)

    def decode(self, anchor: torch.Tensor) -> torch.Tensor:
        """Decode latent anchor into reconstructed semantic representation."""
        return self.decoder(anchor)

    def forward_reconstruction_from_texts(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Full RSA forward: text -> anchor -> reconstructed vector."""
        encoder_inputs, padding_mask = self.prepare_encoder_inputs_from_texts(texts)
        anchor = self.encode_anchor_from_inputs(encoder_inputs, padding_mask)
        recon = self.decode(anchor)
        return anchor, recon

    def create_anchor(self, text: str) -> torch.Tensor:
        """Encode a single text string into a compressed semantic anchor."""
        anchor, _ = self.forward_reconstruction_from_texts([text])
        if anchor.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Anchor dim mismatch: got {anchor.shape[-1]}, expected {self.latent_dim}."
            )
        return anchor

    def reverse_anchor(self, latent_vector: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Decode latent vector back into reconstructed semantic representation."""
        latent = torch.as_tensor(latent_vector, dtype=torch.float32, device=self.device)
        if latent.ndim == 1:
            latent = latent.unsqueeze(0)
        if latent.ndim != 2:
            raise ValueError(f"Latent tensor must be 2D (B, D), got shape {tuple(latent.shape)}.")
        if latent.shape[-1] != self.latent_dim:
            raise ValueError(
                f"Latent dim mismatch: got {latent.shape[-1]}, expected {self.latent_dim}."
            )

        reconstructed = self.decode(latent)  # (B, 768)

        if reconstructed.shape[-1] != self.token_dim:
            raise ValueError(
                f"Reconstruction dim mismatch: got {reconstructed.shape[-1]}, "
                f"expected {self.token_dim}."
            )
        return reconstructed

    def save_checkpoint(self, path: str | Path) -> Path:
        """Persist RSA weights + minimal config for reproducible eval."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "backbone_model": self.backbone_model,
            "token_dim": self.token_dim,
            "latent_dim": self.latent_dim,
            "max_seq_len": self.max_seq_len,
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "roberta_proj": self.roberta_proj.state_dict(),
        }
        torch.save(payload, out)
        return out

    @classmethod
    def load_checkpoint(cls, path: str | Path, device: str | None = None) -> "RSALogic":
        try:
            ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(Path(path), map_location="cpu")
        token_dim = int(ckpt.get("token_dim", 768))
        latent_dim = int(ckpt.get("latent_dim", 256))
        max_seq_len = int(ckpt.get("max_seq_len", 128))
        backbone_model = str(ckpt.get("backbone_model", "roberta-base"))

        rsa = cls(
            encoder=RSAEncoder(d_model=latent_dim, max_seq_len=max_seq_len),
            decoder=RSADecoder(latent_dim=latent_dim, output_dim=token_dim),
            token_dim=token_dim,
            latent_dim=latent_dim,
            max_seq_len=max_seq_len,
            device=device,
            backbone_model=backbone_model,
        )
        rsa.encoder.load_state_dict(ckpt["encoder"])
        rsa.decoder.load_state_dict(ckpt["decoder"])
        if "roberta_proj" in ckpt:
            rsa.roberta_proj.load_state_dict(ckpt["roberta_proj"])
        return rsa

    def verify_reversibility(
        self,
        original_vector: torch.Tensor | np.ndarray,
        reconstructed_vector: torch.Tensor | np.ndarray,
    ) -> dict[str, float]:
        """Compare original and reconstructed vectors with loss/fidelity metrics."""
        original = torch.as_tensor(original_vector, dtype=torch.float32, device=self.device)
        reconstructed = torch.as_tensor(reconstructed_vector, dtype=torch.float32, device=self.device)

        if original.ndim == 1:
            original = original.unsqueeze(0)
        if reconstructed.ndim == 1:
            reconstructed = reconstructed.unsqueeze(0)

        if original.shape != reconstructed.shape:
            raise ValueError(
                f"Shape mismatch for reversibility check: {tuple(original.shape)} vs "
                f"{tuple(reconstructed.shape)}."
            )

        mse = F.mse_loss(reconstructed, original).item()
        cosine = F.cosine_similarity(reconstructed, original, dim=-1).mean().item()
        fidelity = max(0.0, min(1.0, (cosine + 1.0) / 2.0))

        return {
            "loss_mse": float(mse),
            "cosine_similarity": float(cosine),
            "fidelity": float(fidelity),
        }

    def run_langgraph_agents(self, text: str) -> dict[str, Any]:
        """Optional bridge: create anchor, then pass it into LangGraph agents."""
        from agents.graph import build_agent_graph

        anchor = self.create_anchor(text)
        graph = build_agent_graph()

        initial_state: dict[str, Any] = {
            "messages": [HumanMessage(content=text)],
            "semantic_anchor": anchor.detach().cpu().numpy(),
            "drift_history": [],
        }
        return graph.invoke(initial_state)

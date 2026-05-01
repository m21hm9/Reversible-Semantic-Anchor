from __future__ import annotations

import torch
from transformers import AutoModel, AutoTokenizer


class ClsTargetEncoder:
    """Encode texts into a pooled [CLS]-style representation from a HF encoder."""

    def __init__(self, model_name: str = "roberta-base", device: str | None = None) -> None:
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.hidden_size = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode(
        self,
        texts: list[str],
        *,
        max_length: int = 128,
    ) -> torch.Tensor:
        if not texts:
            raise ValueError("texts must be non-empty.")

        enc = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        token_h = outputs.last_hidden_state  # (B, S, H)
        cls_vec = token_h[:, 0, :].contiguous()  # (B, H)
        return cls_vec

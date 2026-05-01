"""
RSA Encoder
===========
6-layer Transformer Encoder that compresses a token sequence into a single
latent vector (semantic anchor).

Compression strategy:
    A learnable [CLS] token is prepended to the sequence.
    After encoding, the [CLS] output is returned as the latent vector.
"""

import torch
import torch.nn as nn
from typing import Optional


class RSAEncoder(nn.Module):
    """
    Compresses a variable-length token sequence into a fixed-size latent
    vector using a 6-layer Transformer Encoder.

    Args:
        d_model       : Embedding dimension (default 256).
        nhead         : Number of attention heads (default 8).
        num_layers    : Number of Transformer encoder layers (default 6).
        dim_feedforward: Inner dimension of the FFN sublayer (default 1024).
        dropout       : Dropout probability (default 0.1).
        max_seq_len   : Maximum supported sequence length (default 512).
    """

    def __init__(
        self,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()

        self.d_model = d_model

        # Learnable [CLS] token — aggregates the global sequence semantics
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Learnable positional embeddings (seq_len + 1 for the CLS token)
        self.pos_embedding = nn.Parameter(
            torch.zeros(1, max_seq_len + 1, d_model)
        )
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # Transformer Encoder with Pre-LN for training stability
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,   # input shape: (B, S, d_model)
            norm_first=True,    # Pre-LN
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x                   : (B, S, d_model) — input token embeddings.
            src_key_padding_mask: (B, S) bool tensor; True = padding position.

        Returns:
            latent: (B, d_model) — semantic anchor (latent vector).
        """
        B, S, _ = x.shape

        # 1. Prepend [CLS] token
        cls_tokens = self.cls_token.expand(B, -1, -1)   # (B, 1, d_model)
        x = torch.cat([cls_tokens, x], dim=1)            # (B, S+1, d_model)

        # 2. Add positional embeddings
        x = x + self.pos_embedding[:, : S + 1, :]
        x = self.dropout(x)

        # 3. Extend padding mask to cover the CLS token (never masked)
        if src_key_padding_mask is not None:
            cls_mask = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
            src_key_padding_mask = torch.cat(
                [cls_mask, src_key_padding_mask], dim=1
            )

        # 4. Transformer encoding
        encoded = self.transformer_encoder(
            x, src_key_padding_mask=src_key_padding_mask
        )  # (B, S+1, d_model)

        # 5. Return the [CLS] position as the latent vector
        latent = encoded[:, 0, :]  # (B, d_model)
        return latent

"""
RSA Decoder — MLP: Latent Vector -> Semantic Reconstruction
Architecture: 256 -> 512 -> 256 -> 768
"""

import torch
import torch.nn as nn


class RSADecoder(nn.Module):
    """
    MLP Decoder that reconstructs semantic intent from a latent vector.

    Layer structure:
        Linear(256, 512)  -> GELU -> LayerNorm -> Dropout
        Linear(512, 256)  -> GELU -> LayerNorm -> Dropout
        Linear(256, 768)  (output layer, no activation)
    """

    def __init__(
        self,
        latent_dim: int = 256,
        output_dim: int = 768,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.decoder = nn.Sequential(
            # Block 1: 256 -> 512
            nn.Linear(latent_dim, 512),
            nn.GELU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),

            # Block 2: 512 -> 256
            nn.Linear(512, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Dropout(dropout),

            # Block 3: 256 -> 768 (output layer)
            nn.Linear(256, output_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        latent : Tensor, shape (B, 256)
            Latent vector output from the encoder.

        Returns
        -------
        reconstruction : Tensor, shape (B, 768)
            Reconstructed semantic representation.
        """
        return self.decoder(latent)

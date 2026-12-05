"""Denoising Autoencoder (DAE) input-purification baseline (differentiable end-to-end)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.backbones import NIDSClassifier
from src.models.norm import FixedAffineNorm


class DenoisingAutoencoder(nn.Module):
    """MLP denoising autoencoder operating on Layer-0 normalized features."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, in_dim),
        )

    def forward(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x_norm))


class DAENIDSClassifier(NIDSClassifier):
    """End-to-end differentiable DAE purifier chained into a physical-input NIDS classifier."""

    def __init__(
        self,
        dae: DenoisingAutoencoder,
        backbone: NIDSClassifier,
    ) -> None:
        super().__init__(norm=backbone.norm, in_dim=backbone.in_dim, num_classes=backbone.num_classes)
        self.dae = dae
        self.backbone = backbone

    def encode_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        x_purified = self.dae(x_norm)
        return self.backbone.encode_normalized(x_purified)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.backbone.head(h)


def pretrain_dae(
    dae: DenoisingAutoencoder,
    norm: FixedAffineNorm,
    loader: DataLoader,
    device: torch.device,
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    noise_std: float = 0.2,
    mask_prob: float = 0.1,
) -> float:
    """Pretrain DAE in FP32 to denoise corrupted normalized features, then freeze its weights."""
    dae.to(device).train()
    norm_dev = norm.to(device)
    opt = torch.optim.AdamW(dae.parameters(), lr=float(lr), weight_decay=1e-4)

    last_loss = 0.0
    for _ in range(max(1, int(epochs))):
        total_loss = 0.0
        n_batches = 0
        for batch in loader:
            xb = batch[0].to(device=device, dtype=torch.float32, non_blocking=True)
            with torch.no_grad():
                x_clean = norm_dev(xb)
                keep_mask = (torch.rand_like(x_clean) >= float(mask_prob)).to(dtype=torch.float32)
                x_corrupt = x_clean * keep_mask + float(noise_std) * torch.randn_like(x_clean)
            opt.zero_grad(set_to_none=True)
            recon = dae(x_corrupt)
            loss = F.mse_loss(recon, x_clean)
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().item())
            n_batches += 1
        last_loss = total_loss / float(max(1, n_batches))

    dae.eval()
    for p in dae.parameters():
        p.requires_grad_(False)
    return last_loss

"""NIDS classification backbones operating directly on physical-unit float32 inputs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.norm import FixedAffineNorm


def _compute_u_margin(logits: torch.Tensor, benign_idx: int) -> torch.Tensor:
    """Compute u(x) = z_b(x) - logsumexp(z_{c!=b}(x)) stably in float32."""
    num_classes = logits.shape[-1]
    if not (0 <= benign_idx < num_classes):
        raise ValueError(f"benign_idx={benign_idx} out of range [0, {num_classes})")
    z_b = logits[:, benign_idx]
    mal_indices = [idx for idx in range(num_classes) if idx != benign_idx]
    z_mal = logits[:, mal_indices]
    return z_b - torch.logsumexp(z_mal, dim=-1)


class NIDSClassifier(nn.Module):
    """Base NIDS classifier pairing Layer-0 FixedAffineNorm with a backbone network."""

    def __init__(self, norm: FixedAffineNorm, in_dim: int, num_classes: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if norm.center.numel() != in_dim:
            raise ValueError(
                f"norm dimension ({norm.center.numel()}) does not match in_dim ({in_dim})"
            )
        self.norm = norm
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)

    def encode_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def head(self, h: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode(self, x_phys: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x_phys)
        return self.encode_normalized(x_norm)

    def forward(self, x_phys: torch.Tensor) -> torch.Tensor:
        h = self.encode(x_phys)
        return self.head(h)

    def predict_proba(self, x_phys: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x_phys), dim=-1)

    def malicious_score(self, x_phys: torch.Tensor, benign_idx: int) -> torch.Tensor:
        """Return unified alert score S_mal(x) = 1 - p(b|x) = sigmoid(-u(x))."""
        logits = self.forward(x_phys)
        u = _compute_u_margin(logits, benign_idx)
        return torch.sigmoid(-u)


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNet1D(NIDSClassifier):
    """Primary tabular ResNet-1D backbone for NIDS flow features."""

    def __init__(
        self,
        norm: FixedAffineNorm,
        in_dim: int,
        num_classes: int,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        dropout: float = 0.15,
    ) -> None:
        super().__init__(norm=norm, in_dim=in_dim, num_classes=num_classes)
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.Sequential(
            *[_ResidualBlock(hidden_dim, dropout) for _ in range(num_blocks)]
        )
        self.post_norm = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def encode_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x_norm)
        h = self.blocks(h)
        return self.post_norm(h)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.classifier(h)


class MLP(NIDSClassifier):
    """Secondary MLP backbone for NIDS cross-architecture validation."""

    def __init__(
        self,
        norm: FixedAffineNorm,
        in_dim: int,
        num_classes: int,
        hidden_dims: tuple[int, ...] = (256, 256, 128),
        dropout: float = 0.15,
    ) -> None:
        super().__init__(norm=norm, in_dim=in_dim, num_classes=num_classes)
        if not hidden_dims:
            raise ValueError("hidden_dims must be non-empty")
        layers: list[nn.Module] = []
        prev_dim = in_dim
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.LayerNorm(h_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_dim, num_classes)

    def encode_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        return self.encoder(x_norm)

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.classifier(h)


class FTTransformer(NIDSClassifier):
    """Feature-Tokenizer Transformer surrogate for cross-architecture transfer."""

    def __init__(
        self,
        norm: FixedAffineNorm,
        in_dim: int,
        num_classes: int,
        d_token: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(norm=norm, in_dim=in_dim, num_classes=num_classes)
        self.feature_weight = nn.Parameter(torch.empty(in_dim, d_token))
        self.feature_bias = nn.Parameter(torch.empty(in_dim, d_token))
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.feature_weight, std=0.02)
        nn.init.zeros_(self.feature_bias)
        nn.init.normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_token,
            nhead=n_heads,
            dim_feedforward=d_token * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.post_norm = nn.Sequential(
            nn.LayerNorm(d_token),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(d_token, num_classes)

    def encode_normalized(self, x_norm: torch.Tensor) -> torch.Tensor:
        bsz = x_norm.shape[0]
        tokens = x_norm.unsqueeze(-1) * self.feature_weight.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        cls_tokens = self.cls_token.expand(bsz, -1, -1)
        seq = torch.cat([cls_tokens, tokens], dim=1)
        out = self.transformer(seq)
        return self.post_norm(out[:, 0, :])

    def head(self, h: torch.Tensor) -> torch.Tensor:
        return self.classifier(h)


def build_model(
    arch: str,
    norm: FixedAffineNorm,
    in_dim: int,
    num_classes: int,
    **kwargs,
) -> NIDSClassifier:
    """Factory function for ResNet1D, MLP, and FTTransformer."""
    key = arch.lower().strip()
    if key == "resnet1d":
        return ResNet1D(norm=norm, in_dim=in_dim, num_classes=num_classes, **kwargs)
    if key == "mlp":
        return MLP(norm=norm, in_dim=in_dim, num_classes=num_classes, **kwargs)
    if key in ("ft_transformer", "fttransformer"):
        return FTTransformer(norm=norm, in_dim=in_dim, num_classes=num_classes, **kwargs)
    raise ValueError(f"Unknown model architecture: {arch!r}")

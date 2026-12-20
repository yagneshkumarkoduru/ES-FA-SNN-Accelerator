"""Batch Normalization Through Time (BNTT) for SNNs.

BNTT applies batch normalization per timestep in SNNs, improving training
stability and allowing deeper networks. Based on Kim et al. 2021 "Optimizing
Deep Spiking Neural Networks" (NeurIPS 2020 Workshop).
"""

import torch
import torch.nn as nn
class BNTT1d(nn.Module):
    """Batch Normalization Through Time for 1D SNN features.

    Maintains separate BN statistics per timestep to handle temporal dynamics.
    """

    def __init__(
        self,
        num_features: int,
        num_timesteps: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_timesteps = num_timesteps
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        self.track_running_stats = track_running_stats

        # Separate BN per timestep
        self.bns = nn.ModuleList(
            [
                nn.BatchNorm1d(
                    num_features,
                    eps=eps,
                    momentum=momentum,
                    affine=affine,
                    track_running_stats=track_running_stats,
                )
                for _ in range(num_timesteps)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, num_features, num_timesteps)
        Returns:
            Normalized tensor of same shape
        """
        if x.dim() != 3 or x.shape[1] != self.num_features or x.shape[2] != self.num_timesteps:
            raise ValueError(
                f"expected (batch, {self.num_features}, {self.num_timesteps}), got {tuple(x.shape)}"
            )

        # x: (batch, features, timesteps)
        outputs = []
        for t in range(self.num_timesteps):
            # Extract timestep t: (batch, features)
            xt = x[:, :, t]
            # Apply BN for this timestep
            xt_norm = self.bns[t](xt)
            outputs.append(xt_norm.unsqueeze(2))

        return torch.cat(outputs, dim=2)

class BNTT2d(nn.Module):
    """Batch Normalization Through Time for 2D SNN features (CNN)."""

    def __init__(
        self,
        num_features: int,
        num_timesteps: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ):
        super().__init__()
        self.num_features = num_features
        self.num_timesteps = num_timesteps

        # Separate BN per timestep
        self.bns = nn.ModuleList(
            [
                nn.BatchNorm2d(
                    num_features,
                    eps=eps,
                    momentum=momentum,
                    affine=affine,
                    track_running_stats=track_running_stats,
                )
                for _ in range(num_timesteps)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (batch, num_features, height, width, timesteps)
        Returns:
            Normalized tensor of same shape
        """
        # Assume (batch, features, height, width, timesteps)
        if x.dim() == 5 and x.shape[-1] == self.num_timesteps:
            outputs = []
            for t in range(self.num_timesteps):
                xt = x[:, :, :, :, t]  # (batch, features, H, W)
                xt_norm = self.bns[t](xt)
                outputs.append(xt_norm.unsqueeze(-1))
            return torch.cat(outputs, dim=-1)
        else:
            raise ValueError(f"Expected 5D input with timesteps in last dim, got {x.shape}")


if __name__ == "__main__":
    # Test BNTT1d
    batch_size = 8
    num_features = 128
    num_timesteps = 100

    bntt = BNTT1d(num_features, num_timesteps)
    x = torch.randn(batch_size, num_features, num_timesteps)
    y = bntt(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    print("BNTT self-check passed")

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConfidenceExtractor(nn.Module):
    """Extract a confidence map from FFS cost-volume probabilities."""

    def __init__(self, mode: str = "learned"):
        super().__init__()
        self.mode = mode
        if mode == "learned":
            self.head = nn.Sequential(
                nn.Conv2d(2, 16, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(16, 1, 1),
                nn.Sigmoid(),
            )

    def forward(self, cost_prob: torch.Tensor) -> torch.Tensor:
        peak = cost_prob.max(dim=1, keepdim=True)[0]
        if self.mode == "peak":
            return peak

        eps = 1e-8
        entropy = -(cost_prob * torch.log(cost_prob + eps)).sum(dim=1, keepdim=True)
        max_entropy = torch.log(
            torch.tensor(cost_prob.shape[1], dtype=torch.float32, device=cost_prob.device)
        )
        inv_entropy = 1.0 - entropy / (max_entropy + eps)
        if self.mode == "entropy":
            return inv_entropy

        return self.head(torch.cat([peak, inv_entropy], dim=1))


class FeatureAdapter(nn.Module):
    """Adapt frozen FFS features and optional context/GRU states to a compact map."""

    def __init__(
        self,
        ffs_feat_dims: list[int],
        out_channels: int = 96,
        use_context: bool = True,
        use_gru: bool = True,
        context_net_dim: int = 128,
        context_inp_dim: int = 128,
    ):
        super().__init__()
        self.use_context = use_context
        self.use_gru = use_gru
        in_channels = ffs_feat_dims[0]
        if use_context:
            in_channels += context_net_dim + context_inp_dim
        if use_gru:
            in_channels += context_net_dim
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat, context_net=None, context_inp=None, gru_hidden=None):
        x = feat[0]
        extras = []
        if self.use_context and context_net is not None and context_inp is not None:
            extras.extend([context_net, context_inp])
        if self.use_gru and gru_hidden is not None:
            extras.append(gru_hidden)
        if extras:
            x = torch.cat([x, *extras], dim=1)
        return self.proj(x)


class GaussianHead(nn.Module):
    """Full-resolution parent Gaussian head plus a small learned CAGS splitter."""

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 64,
        split_hidden_dim: int = 32,
        confidence_alpha: float = 0.3,
        confidence_beta: float = 0.3,
        max_scale: float = 0.003,
        k_max: int = 4,
        max_pos_offset: float = 0.002,
    ):
        super().__init__()
        self.k_sub = int(k_max) - 1
        if self.k_sub < 1:
            raise ValueError("k_max must be >= 2 for CAGS")
        self.confidence_alpha = float(confidence_alpha)
        self.confidence_beta = float(confidence_beta)
        self.max_scale = float(max_scale)
        self.max_pos_offset = float(max_pos_offset)

        self.shared = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.rot_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 4, 1),
        )
        self.scale_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 3, 1),
            nn.Softplus(beta=1),
        )
        self.opacity_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, 1, 1),
            nn.Sigmoid(),
        )

        self.split_net = nn.Sequential(
            nn.Conv2d(in_channels - 1, split_hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(split_hidden_dim, split_hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(split_hidden_dim, self.k_sub, 1),
            nn.Sigmoid(),
        )
        out_per_sub = 3 + 4 + 3 + 1
        self.sub_residual = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, self.k_sub * out_per_sub, 1),
        )

    def forward(
        self,
        feat_full: torch.Tensor,
        image_01: torch.Tensor,
        confidence_full: torch.Tensor,
        parent_xyz: torch.Tensor,
        parent_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        B, _, H, W = image_01.shape
        head_input = torch.cat([feat_full, image_01, confidence_full], dim=1)
        shared = self.shared(head_input)

        rot_map = F.normalize(self.rot_head(shared), dim=1)
        scale_base = torch.clamp_max(self.scale_head(shared), self.max_scale)
        scale_map = scale_base * (
            self.confidence_alpha + (1.0 - self.confidence_alpha) * confidence_full
        )
        opacity_base = self.opacity_head(shared)
        opacity_map = opacity_base * (
            self.confidence_beta + (1.0 - self.confidence_beta) * confidence_full
        )

        split_input = torch.cat([feat_full, image_01], dim=1)
        split_weights = self.split_net(split_input)
        raw = self.sub_residual(shared).view(B, self.k_sub, 11, H, W)
        delta_xyz = torch.tanh(raw[:, :, :3]) * self.max_pos_offset
        delta_rot = raw[:, :, 3:7] * 0.1
        delta_scale = torch.sigmoid(raw[:, :, 7:10])
        delta_opacity = torch.sigmoid(raw[:, :, 10:11])

        parent_xyz_map = parent_xyz.view(B, H, W, 3).permute(0, 3, 1, 2)
        parent_xyz_exp = parent_xyz_map.unsqueeze(1).expand(-1, self.k_sub, -1, -1, -1)
        parent_rot_exp = rot_map.unsqueeze(1).expand(-1, self.k_sub, -1, -1, -1)
        parent_scale_exp = scale_map.unsqueeze(1).expand(-1, self.k_sub, -1, -1, -1)
        parent_opacity_exp = opacity_map.unsqueeze(1).expand(-1, self.k_sub, -1, -1, -1)
        parent_rgb_exp = image_01.unsqueeze(1).expand(-1, self.k_sub, -1, -1, -1)

        sub_xyz = parent_xyz_exp + delta_xyz
        sub_rot = F.normalize(parent_rot_exp + delta_rot, dim=2)
        sub_scale = parent_scale_exp * (0.5 + delta_scale)
        sub_opacity = parent_opacity_exp * delta_opacity * split_weights.unsqueeze(2)
        sub_rgb = parent_rgb_exp
        sub_valid = parent_valid.view(B, 1, H, W).expand(-1, self.k_sub, -1, -1)

        def flat_map(x: torch.Tensor, channels: int) -> torch.Tensor:
            return x.permute(0, 2, 3, 1).reshape(B, H * W, channels)

        def flat_sub(x: torch.Tensor, channels: int) -> torch.Tensor:
            return x.permute(0, 1, 3, 4, 2).reshape(B, self.k_sub * H * W, channels)

        return {
            "rot": flat_map(rot_map, 4),
            "scale": flat_map(scale_map, 3),
            "opacity": flat_map(opacity_map, 1),
            "rot_map": rot_map,
            "scale_map": scale_map,
            "opacity_map": opacity_map,
            "split_weights": split_weights,
            "sub_xyz": flat_sub(sub_xyz, 3),
            "sub_rot": flat_sub(sub_rot, 4),
            "sub_scale": flat_sub(sub_scale, 3),
            "sub_opacity": flat_sub(sub_opacity, 1),
            "sub_rgb": flat_sub(sub_rgb, 3),
            "sub_valid": sub_valid.reshape(B, self.k_sub * H * W),
        }

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class FFSFeatures:
    backbone_feats_left: list[torch.Tensor] = field(default_factory=list)
    backbone_feats_right: list[torch.Tensor] = field(default_factory=list)
    disparity: Optional[torch.Tensor] = None
    disparity_1_4: Optional[torch.Tensor] = None
    cost_prob: Optional[torch.Tensor] = None
    context_net: Optional[torch.Tensor] = None
    context_inp: Optional[torch.Tensor] = None
    gru_hidden: Optional[torch.Tensor] = None
    mask_feat_4: Optional[torch.Tensor] = None
    stem_2x: Optional[torch.Tensor] = None


def _load_ffs_model_and_funcs(model_path: str, ffs_root: str):
    saved_core = {}
    for key in list(sys.modules):
        if key == "core" or key.startswith("core."):
            saved_core[key] = sys.modules.pop(key)
    saved_utils = sys.modules.pop("Utils", None)
    sys.path.insert(0, ffs_root)
    try:
        import core.foundation_stereo  # noqa: F401

        model = torch.load(model_path, map_location="cpu", weights_only=False)
        from core.geometry import Combined_Geo_Encoding_Volume
        from core.submodule import (
            build_concat_volume_optimized_pytorch1,
            build_gwc_volume_optimized_pytorch1,
            disparity_regression,
        )

        funcs = {
            "build_gwc": build_gwc_volume_optimized_pytorch1,
            "build_concat": build_concat_volume_optimized_pytorch1,
            "disp_regression": disparity_regression,
            "geo_encoding_volume": Combined_Geo_Encoding_Volume,
        }
    finally:
        for key in list(sys.modules):
            if key == "core" or key.startswith("core."):
                del sys.modules[key]
        if "Utils" in sys.modules:
            del sys.modules["Utils"]
        sys.modules.update(saved_core)
        if saved_utils is not None:
            sys.modules["Utils"] = saved_utils
        if ffs_root in sys.path:
            sys.path.remove(ffs_root)
    return model, funcs


class _InputPadder:
    def __init__(self, dims, divis_by: int = 32):
        self.ht, self.wd = dims[-2:]
        pad_ht = (((self.ht // divis_by) + 1) * divis_by - self.ht) % divis_by
        pad_wd = (((self.wd // divis_by) + 1) * divis_by - self.wd) % divis_by
        self._pad = [pad_wd // 2, pad_wd - pad_wd // 2, pad_ht // 2, pad_ht - pad_ht // 2]

    def pad(self, *inputs):
        return [F.pad(x, self._pad, mode="replicate") for x in inputs]

    def unpad(self, x: torch.Tensor) -> torch.Tensor:
        ht, wd = x.shape[-2:]
        top, bottom = self._pad[2], ht - self._pad[3]
        left, right = self._pad[0], wd - self._pad[1]
        return x[..., top:bottom, left:right]


class FFSFeatureExtractor(nn.Module):
    """Frozen Fast-FoundationStereo wrapper that exposes disparity and features."""

    def __init__(self, cfg):
        super().__init__()
        ffs_cfg = cfg.ffs
        logging.info("[FFSCAGS] loading FFS: %s", ffs_cfg.model_path)
        self.ffs, self._ffs_funcs = _load_ffs_model_and_funcs(
            str(ffs_cfg.model_path), str(ffs_cfg.ffs_root)
        )
        self.ffs.args.valid_iters = int(getattr(ffs_cfg, "valid_iters", 8))
        self.ffs.args.max_disp = int(getattr(ffs_cfg, "max_disp", 320))
        self.valid_iters = self.ffs.args.valid_iters
        self.max_disp = self.ffs.args.max_disp
        self.ffs.eval()
        for param in self.ffs.parameters():
            param.requires_grad = False
        self.ffs.cuda()

        self._feat_dims = list(self.ffs.feature.d_out)
        self._volume_dim = getattr(self.ffs, "volume_dim", 28)
        self._context_net_dim, self._context_inp_dim = self._probe_context_dims()

    @property
    def feat_dims(self) -> list[int]:
        return self._feat_dims

    @property
    def context_net_dim(self) -> int:
        return self._context_net_dim

    @property
    def context_inp_dim(self) -> int:
        return self._context_inp_dim

    def freeze_bn(self) -> None:
        self.ffs.eval()

    def _probe_context_dims(self) -> tuple[int, int]:
        device = next(self.ffs.parameters()).device
        with torch.no_grad():
            dummy0 = torch.zeros(1, self._feat_dims[0], 4, 4, device=device)
            dummy1 = torch.zeros(1, self._feat_dims[1], 2, 2, device=device)
            dummy2 = torch.zeros(1, self._feat_dims[2], 1, 1, device=device)
            cnet_out = list(self.ffs.cnet(dummy0, dummy1, dummy2))
            return cnet_out[0][0].shape[1], cnet_out[0][1].shape[1]

    @staticmethod
    def _gps_to_ffs_image(img: torch.Tensor) -> torch.Tensor:
        return (img + 1.0) * 127.5

    @staticmethod
    def _shift_image_left(img: torch.Tensor, shift_px: int) -> torch.Tensor:
        if shift_px <= 0:
            return img
        width = img.shape[-1]
        if shift_px >= width:
            return torch.zeros_like(img)
        out = torch.zeros_like(img)
        out[..., : width - shift_px] = img[..., shift_px:]
        return out

    def _build_gwc_volume(self, feat_l, feat_r):
        return self._ffs_funcs["build_gwc"](
            feat_l,
            feat_r,
            self.ffs.args.max_disp // 4,
            self.ffs.cv_group,
            normalize=self.ffs.args.normalize,
        )

    def _build_concat_volume(self, left_tmp, right_tmp):
        return self._ffs_funcs["build_concat"](
            left_tmp, right_tmp, maxdisp=self.ffs.args.max_disp // 4
        )

    def _forward_ffs_with_features(
        self, image1: torch.Tensor, image2: torch.Tensor
    ) -> FFSFeatures:
        ffs = self.ffs
        batch = image1.shape[0]
        result = FFSFeatures()

        mean = image1.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = image1.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        img1_norm = (image1 / 255.0 - mean) / std
        img2_norm = (image2 / 255.0 - mean) / std

        with torch.amp.autocast(
            "cuda", enabled=ffs.args.mixed_precision, dtype=torch.float16
        ):
            out = ffs.feature(torch.cat([img1_norm, img2_norm], dim=0))
            features_left = [o[:batch] for o in out]
            features_right = [o[batch:] for o in out]
            stem_2x = ffs.stem_2(img1_norm)
            result.backbone_feats_left = [f.detach().float() for f in features_left]
            result.backbone_feats_right = [f.detach().float() for f in features_right]
            result.stem_2x = stem_2x.detach().float()

            gwc_volume = self._build_gwc_volume(features_left[0], features_right[0])
            left_tmp = ffs.proj_cmb(features_left[0])
            right_tmp = ffs.proj_cmb(features_right[0])
            concat_volume = self._build_concat_volume(left_tmp, right_tmp)
            comb_volume = torch.cat([gwc_volume, concat_volume], dim=1)
            comb_volume = ffs.corr_stem(comb_volume)
            comb_volume = ffs.corr_feature_att(comb_volume, features_left[0])
            comb_volume = ffs.cost_agg(comb_volume, features_left)
            logits = ffs.classifier(comb_volume).squeeze(1)
            prob = F.softmax(logits, dim=1)
            result.cost_prob = prob.detach()

        init_disp = self._ffs_funcs["disp_regression"](
            prob.float(), ffs.args.max_disp // 4
        )

        with torch.amp.autocast(
            "cuda", enabled=ffs.args.mixed_precision, dtype=torch.float16
        ):
            cnet_list = list(ffs.cnet(features_left[0], features_left[1], features_left[2]))
            net_list = [torch.tanh(x[0]) for x in cnet_list]
            inp_list = [torch.relu(x[1]) for x in cnet_list]
            inp_list = [ffs.cam(x) * x for x in inp_list]
            att = [ffs.sam(x) for x in inp_list]

        result.context_net = net_list[0].detach().float()
        result.context_inp = inp_list[0].detach().float()

        dtype = ffs.dtype
        geo_fn = self._ffs_funcs["geo_encoding_volume"](
            features_left[0].to(dtype),
            features_right[0].to(dtype),
            comb_volume.to(dtype),
            num_levels=ffs.args.corr_levels,
        )
        bsz, _, height, width = features_left[0].shape
        coords = torch.arange(
            width, dtype=torch.float, device=init_disp.device
        ).reshape(1, 1, width, 1).repeat(bsz, height, 1, 1)
        disp = init_disp.to(dtype)

        for _ in range(self.valid_iters):
            disp = disp.detach()
            geo_feat = geo_fn(disp, coords, dx=ffs.dx, low_memory=True)
            with torch.amp.autocast(
                "cuda", enabled=ffs.args.mixed_precision, dtype=torch.float16
            ):
                net_list, mask_feat_4, delta_disp = ffs.update_block(
                    net_list, inp_list, geo_feat.to(dtype), disp, att
                )
            disp = disp + delta_disp.to(dtype)

        result.gru_hidden = net_list[0].detach().float()
        result.mask_feat_4 = mask_feat_4.detach().float()
        result.disparity_1_4 = disp.detach().float()
        result.disparity = ffs.upsample_disp(
            disp.to(dtype), mask_feat_4.to(dtype), stem_2x.to(dtype)
        ).detach().float().clamp(min=1e-6)
        return result

    def forward(self, data: dict, *, return_both_views: bool = True) -> dict[str, FFSFeatures]:
        left_img = self._gps_to_ffs_image(data["lmain"]["img"])
        right_img = self._gps_to_ffs_image(data["rmain"]["img"])

        cx_l = data["lmain"]["intr"][:, 0, 2]
        cx_r = data["lmain"]["ref_intr"][:, 0, 2]
        cx_shift = int(torch.round(cx_r - cx_l).item())

        padder = _InputPadder(left_img.shape, divis_by=32)
        left_padded, right_padded = padder.pad(left_img, right_img)
        right_shifted = self._shift_image_left(right_padded, cx_shift)
        with torch.no_grad():
            left_feats = self._forward_ffs_with_features(left_padded, right_shifted)
        left_feats.disparity = padder.unpad(left_feats.disparity).clamp(min=1e-6)
        output = {"left": left_feats}

        if return_both_views:
            right_flipped = torch.flip(right_padded, dims=[-1])
            left_flipped = torch.flip(left_padded, dims=[-1])
            left_shifted = self._shift_image_left(left_flipped, cx_shift)
            with torch.no_grad():
                right_feats = self._forward_ffs_with_features(right_flipped, left_shifted)
            right_feats.disparity = padder.unpad(
                torch.flip(right_feats.disparity, dims=[-1])
            ).clamp(min=1e-6)
            right_feats.backbone_feats_left = [
                torch.flip(f, dims=[-1]) for f in right_feats.backbone_feats_left
            ]
            right_feats.backbone_feats_right = [
                torch.flip(f, dims=[-1]) for f in right_feats.backbone_feats_right
            ]
            right_feats.disparity_1_4 = torch.flip(right_feats.disparity_1_4, dims=[-1])
            right_feats.cost_prob = torch.flip(right_feats.cost_prob, dims=[-1])
            right_feats.gru_hidden = torch.flip(right_feats.gru_hidden, dims=[-1])
            right_feats.context_net = torch.flip(right_feats.context_net, dims=[-1])
            right_feats.context_inp = torch.flip(right_feats.context_inp, dims=[-1])
            output["right"] = right_feats

        return output

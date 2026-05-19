from __future__ import annotations

from typing import Any

import cv2
import matplotlib.cm as cm
import numpy as np
import torch


def _img_tensor_to_np(img: torch.Tensor) -> np.ndarray:
    if img.dim() == 4:
        img = img[0]
    img = img.detach().float().cpu().clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def _depth_to_color(depth: torch.Tensor, label: str = "") -> np.ndarray:
    d = depth[0] if depth.dim() == 4 else depth
    d = d[0].float().detach().cpu().numpy()
    d_min, d_max = float(d.min()), float(d.max())
    d_norm = np.zeros_like(d) if d_max - d_min < 1e-6 else (d - d_min) / (d_max - d_min)
    image = (cm.inferno(d_norm)[:, :, :3] * 255).astype(np.uint8)
    if label:
        text = f"{label} {d_min:.2f}~{d_max:.2f}m"
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def _diff_to_color(diff: torch.Tensor, label: str = "") -> np.ndarray:
    if diff.dim() == 4:
        d = diff[0, 0].float().abs().detach().cpu().numpy()
    elif diff.dim() == 3:
        d = diff[0].float().abs().detach().cpu().numpy()
    else:
        d = diff.float().abs().detach().cpu().numpy()
    d_max = float(d.max())
    d_norm = np.clip(d / (d_max + 1e-6), 0, 1)
    image = (cm.hot(d_norm)[:, :, :3] * 255).astype(np.uint8)
    if label:
        text = f"{label} max {d_max:.3f}"
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return image


def _mask_to_color(mask: torch.Tensor) -> np.ndarray:
    if mask.dim() == 4:
        m = mask[0, 0].float().detach().cpu().numpy()
    elif mask.dim() == 3:
        m = mask[0].float().detach().cpu().numpy()
    else:
        m = mask.float().detach().cpu().numpy()
    gray = (m * 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def _opacity_to_color(opacity_map: torch.Tensor, height: int, width: int) -> np.ndarray:
    if opacity_map.dim() == 4:
        o = opacity_map[0, 0].float().detach().cpu().numpy()
    elif opacity_map.dim() == 3 and opacity_map.shape[1] != height * width:
        o = opacity_map[0, :, 0].float().detach().cpu().numpy().reshape(1, -1)
        o = cv2.resize(o, (width, height), interpolation=cv2.INTER_NEAREST)
    else:
        o = opacity_map[0, :, 0].float().detach().cpu().numpy().reshape(height, width)
    return (cm.viridis(o)[:, :, :3] * 255).astype(np.uint8)


def _value_to_color(value: torch.Tensor, height: int, width: int, label: str = "") -> np.ndarray:
    if value.dim() == 4:
        return _depth_to_color(value[:, :1], label=label)
    if value.dim() == 3:
        v = value[0].float().detach().cpu()
        if v.dim() == 2 and v.shape[-1] > 1:
            v = v.norm(dim=-1, keepdim=True)
        v_np = v[:, 0].numpy().reshape(1, -1)
        v_np = cv2.resize(v_np, (width, height), interpolation=cv2.INTER_NEAREST)
        v_min, v_max = float(v_np.min()), float(v_np.max())
        v_norm = np.zeros_like(v_np) if v_max - v_min < 1e-6 else (v_np - v_min) / (v_max - v_min)
        image = (cm.inferno(v_norm)[:, :, :3] * 255).astype(np.uint8)
        if label:
            return _labeled(image, label)
        return image
    return _depth_to_color(value, label=label)


def _labeled(image: np.ndarray, text: str) -> np.ndarray:
    if not text:
        return image
    out = image.copy()
    y = max(22, out.shape[0] - 8)
    cv2.putText(out, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _split_prior_to_mask(split_prior: Any) -> np.ndarray:
    if isinstance(split_prior, torch.Tensor):
        return split_prior.detach().float().cpu().numpy()
    return np.asarray(split_prior, dtype=np.float32)


def _resize_to(image: np.ndarray, height: int, width: int, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    if image.shape[:2] == (height, width):
        return image
    return cv2.resize(image, (width, height), interpolation=interpolation)


def _row_mask_to_color(mask: torch.Tensor) -> np.ndarray:
    if mask.dim() == 2:
        values = mask[0].float().detach().cpu().numpy()
    else:
        values = mask.float().detach().cpu().numpy().reshape(-1)
    values = np.clip(values, 0.0, 1.0)
    strip = np.stack([values * 255, values * 255, values * 255], axis=-1).astype(np.uint8)
    return strip[np.newaxis, :, :]


def _mask_vector_to_image(mask: torch.Tensor, height: int, width: int) -> np.ndarray:
    if mask.dim() >= 3:
        image = _mask_to_color(mask)
        return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)
    values = mask.float().detach().cpu().reshape(-1)
    side = int(np.sqrt(values.numel()))
    if side * side == values.numel():
        image = values.view(1, 1, side, side)
        return _mask_to_color(torch.nn.functional.interpolate(image, size=(height, width), mode="nearest"))
    image = _row_mask_to_color(values)
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)


def compose_eval_panels(data: dict, height: int, width: int) -> dict[str, np.ndarray]:
    render_novel = data["novel_view"]["img_pred"]
    gt_novel = data["novel_view"]["img"]
    lm = data["lmain"]
    rm = data["rmain"]

    render_np = _img_tensor_to_np(render_novel)
    gt_np = _img_tensor_to_np(gt_novel)
    diff_np = _diff_to_color(render_novel - gt_novel, label="Diff")
    img_l_vis = _img_tensor_to_np(lm["img"] * 0.5 + 0.5)
    img_r_vis = _img_tensor_to_np(rm["img"] * 0.5 + 0.5)

    def _resize_h(image: np.ndarray, target_h: int) -> np.ndarray:
        if image.shape[0] == target_h:
            return image
        target_w = max(1, int(image.shape[1] * target_h / image.shape[0]))
        return cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    def _pad_width(image: np.ndarray, target: int) -> np.ndarray:
        pad = target - image.shape[1]
        if pad <= 0:
            return image
        left = pad // 2
        right = pad - left
        return np.pad(image, ((0, 0), (left, right), (0, 0)), mode="constant", constant_values=255)

    row_top = np.concatenate([_labeled(img_l_vis, "Input L"), _labeled(img_r_vis, "Input R")], axis=1)
    row_bot = np.concatenate([_labeled(render_np, "Render"), _labeled(gt_np, "GT"), _labeled(diff_np, "Diff")], axis=1)
    target_w = max(row_top.shape[1], row_bot.shape[1])
    overview = np.concatenate([_pad_width(row_top, target_w), _pad_width(row_bot, target_w)], axis=0)

    if "sapd" in data:
        sapd = data["sapd"]
        source_l = _labeled(_img_tensor_to_np(lm["img"] * 0.5 + 0.5), f"SAPD L: {sapd.get('source_l', '')}")
        source_r = _labeled(_img_tensor_to_np(rm["img"] * 0.5 + 0.5), f"SAPD R: {sapd.get('source_r', '')}")
        pseudo_l = _depth_to_color(sapd.get("d_pseudo_l", data["metric_depth_l"]), label="d_pseudo_L")
        pseudo_r = _depth_to_color(sapd.get("d_pseudo_r", data["metric_depth_r"]), label="d_pseudo_R")
        if "fit_l" in sapd and isinstance(sapd["fit_l"], dict) and "inlier_mask" in sapd["fit_l"]:
            inlier_l = _mask_vector_to_image(sapd["fit_l"]["inlier_mask"], height, width)
        else:
            inlier_l = np.zeros((height, width, 3), dtype=np.uint8)
        if "fit_r" in sapd and isinstance(sapd["fit_r"], dict) and "inlier_mask" in sapd["fit_r"]:
            inlier_r = _mask_vector_to_image(sapd["fit_r"]["inlier_mask"], height, width)
        else:
            inlier_r = np.zeros((height, width, 3), dtype=np.uint8)
        source_l = _resize_to(source_l, height, width)
        source_r = _resize_to(source_r, height, width)
        pseudo_l = _resize_to(pseudo_l, height, width)
        pseudo_r = _resize_to(pseudo_r, height, width)
        inlier_l = _resize_to(inlier_l, height, width, interpolation=cv2.INTER_NEAREST)
        inlier_r = _resize_to(inlier_r, height, width, interpolation=cv2.INTER_NEAREST)
        cmp_sapd = np.concatenate([
            _labeled(source_l, "Source L"),
            _labeled(source_r, "Source R"),
            _labeled(pseudo_l, "Pseudo L"),
            _labeled(pseudo_r, "Pseudo R"),
            _labeled(inlier_l, "Inlier L"),
            _labeled(inlier_r, "Inlier R"),
        ], axis=1)
    else:
        cmp_sapd = np.ones((height, width, 3), dtype=np.uint8) * 255

    if "bgl" in data:
        bgl = data["bgl"]
        delta_l = _depth_to_color(bgl.get("delta_l", data["final_depth_l"] - data["metric_depth_l"]), label="delta_L")
        delta_r = _depth_to_color(bgl.get("delta_r", data["final_depth_r"] - data["metric_depth_r"]), label="delta_R")
        ratio_l = _depth_to_color(bgl.get("ratio_l", torch.ones_like(data["final_depth_l"])), label="ratio_L")
        ratio_r = _depth_to_color(bgl.get("ratio_r", torch.ones_like(data["final_depth_r"])), label="ratio_R")
        final_l = _depth_to_color(data["final_depth_l"], label="final_L")
        final_r = _depth_to_color(data["final_depth_r"], label="final_R")
        delta_l = _resize_to(delta_l, height, width)
        delta_r = _resize_to(delta_r, height, width)
        ratio_l = _resize_to(ratio_l, height, width)
        ratio_r = _resize_to(ratio_r, height, width)
        final_l = _resize_to(final_l, height, width)
        final_r = _resize_to(final_r, height, width)
        cmp_bgl = np.concatenate([
            _labeled(delta_l, "Delta L"),
            _labeled(delta_r, "Delta R"),
            _labeled(ratio_l, "Ratio L"),
            _labeled(ratio_r, "Ratio R"),
            _labeled(final_l, "Final L"),
            _labeled(final_r, "Final R"),
        ], axis=1)
    else:
        cmp_bgl = np.ones((height, width, 3), dtype=np.uint8) * 255

    if "wgs" in data:
        wgs = data["wgs"]
        split_prior = _split_prior_to_mask(wgs.get("split_prior", torch.zeros(1, 1, height, width)))
        split_mask = wgs.get("split_mask")
        if isinstance(split_mask, torch.Tensor):
            split_mask_np = _row_mask_to_color(split_mask)
        else:
            split_mask_np = np.zeros((1, width, 3), dtype=np.uint8)
        child_opacity = _opacity_to_color(wgs.get("child_opacity", lm["opacity_maps"]), height, width)
        child_scale = _value_to_color(wgs.get("child_scale", lm["opacity_maps"][:, :1]), height, width, label="child_scale")
        split_prior_np = cv2.resize(split_prior[0, 0], (width, height), interpolation=cv2.INTER_LINEAR)
        split_prior_np = (cm.magma(split_prior_np)[:, :, :3] * 255).astype(np.uint8)
        split_mask_np = cv2.resize(split_mask_np, (width, height), interpolation=cv2.INTER_NEAREST)
        child_opacity = _resize_to(child_opacity, height, width)
        child_scale = _resize_to(child_scale, height, width)
        cmp_wgs = np.concatenate([
            _labeled(split_prior_np, "Split Prior"),
            _labeled(split_mask_np, "Split Mask"),
            _labeled(child_opacity, "Child Opacity"),
            _labeled(child_scale, "Child Scale"),
        ], axis=1)
    else:
        cmp_wgs = np.ones((height, width, 3), dtype=np.uint8) * 255

    return {
        "overview": overview,
        "cmp_sapd": cmp_sapd,
        "cmp_bgl": cmp_bgl,
        "cmp_wgs": cmp_wgs,
    }

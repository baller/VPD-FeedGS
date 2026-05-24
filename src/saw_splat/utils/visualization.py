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


def _tensor_to_heatmap(value: torch.Tensor, height: int, width: int, label: str = "", cmap_name: str = "magma") -> np.ndarray:
    if value.dim() == 4:
        v = value[0, 0].float().detach().cpu().numpy()
    elif value.dim() == 3:
        v = value[0].float().detach().cpu().numpy()
    elif value.dim() == 2:
        v = value.float().detach().cpu().numpy()
    else:
        flat = value.float().detach().cpu().reshape(1, -1).numpy()
        v = cv2.resize(flat, (width, height), interpolation=cv2.INTER_NEAREST)
    v = cv2.resize(v, (width, height), interpolation=cv2.INTER_LINEAR)
    finite = np.isfinite(v)
    if not finite.any():
        v_norm = np.zeros_like(v, dtype=np.float32)
        v_min = v_max = 0.0
    else:
        v_min = float(np.nanmin(v[finite]))
        v_max = float(np.nanmax(v[finite]))
        v_norm = np.zeros_like(v, dtype=np.float32) if v_max - v_min < 1e-8 else (v - v_min) / (v_max - v_min)
    image = (cm.get_cmap(cmap_name)(np.clip(v_norm, 0.0, 1.0))[:, :, :3] * 255).astype(np.uint8)
    text = f"{label} {v_min:.3f}~{v_max:.3f}".strip()
    return _labeled(image, text)


def _tensor_to_grid(value: torch.Tensor, height: int, width: int) -> np.ndarray:
    if value.dim() == 4:
        grid = value[0, 0].float().detach().cpu().numpy()
    elif value.dim() == 3:
        grid = value[0].float().detach().cpu().numpy()
    else:
        flat = value.float().detach().cpu().reshape(-1).numpy()
        if flat.size == height * width:
            grid = flat.reshape(height, width)
        else:
            side = int(np.sqrt(flat.size))
            if side * side == flat.size:
                grid = flat.reshape(side, side)
            else:
                grid = flat.reshape(1, -1)
    return cv2.resize(grid, (width, height), interpolation=cv2.INTER_NEAREST)


def _valid_density_map(data: dict, height: int, width: int) -> torch.Tensor:
    density = torch.zeros(1, 1, height, width)
    for key in ("lmain", "rmain"):
        view = data.get(key, {})
        valid = view.get("pts_valid")
        if not isinstance(valid, torch.Tensor):
            continue
        values = valid[0].float().detach().cpu().reshape(-1)
        if values.numel() == height * width:
            density += values.view(1, 1, height, width)
    return density


def _split_density_map(wgs: dict, height: int, width: int) -> torch.Tensor:
    split_mask = wgs.get("split_mask")
    if isinstance(split_mask, torch.Tensor):
        split_grid = _tensor_to_grid(split_mask.float(), height, width)
    else:
        gamma = wgs.get("gamma", wgs.get("p_split", wgs.get("split_prior")))
        split_grid = _tensor_to_grid(gamma.float(), height, width) if isinstance(gamma, torch.Tensor) else np.zeros((height, width))
    return torch.from_numpy(split_grid).float().view(1, 1, height, width)


def _gaussian_density_map(data: dict, wgs: dict, height: int, width: int) -> torch.Tensor:
    parent_density = _valid_density_map(data, height, width)
    split_density = _split_density_map(wgs, height, width)
    return parent_density + split_density


def _as_xyz_points(value: Any, valid: torch.Tensor | None = None, max_points: int = 20000) -> np.ndarray:
    if not isinstance(value, torch.Tensor) or value.numel() == 0:
        return np.empty((0, 3), dtype=np.float32)
    xyz = value[0].detach().float().cpu()
    if xyz.dim() != 2 or xyz.shape[-1] != 3:
        return np.empty((0, 3), dtype=np.float32)
    if isinstance(valid, torch.Tensor) and valid.numel() == xyz.shape[0]:
        xyz = xyz[valid[0].detach().bool().cpu()] if valid.dim() == 2 else xyz[valid.detach().bool().cpu()]
    xyz_np = xyz.numpy()
    finite = np.isfinite(xyz_np).all(axis=1)
    xyz_np = xyz_np[finite]
    if xyz_np.shape[0] > max_points:
        step = int(np.ceil(xyz_np.shape[0] / max_points))
        xyz_np = xyz_np[::step]
    return xyz_np.astype(np.float32, copy=False)


def _pointcloud_xy_panel(data: dict, wgs: dict, height: int, width: int) -> np.ndarray:
    groups = [
        ("L parent", _as_xyz_points(data.get("lmain", {}).get("xyz"), data.get("lmain", {}).get("pts_valid")), (55, 140, 255)),
        ("R parent", _as_xyz_points(data.get("rmain", {}).get("xyz"), data.get("rmain", {}).get("pts_valid")), (255, 155, 55)),
        ("WGS child", _as_xyz_points(wgs.get("child_xyz"), wgs.get("child_valid")), (80, 235, 120)),
    ]
    points = [pts for _, pts, _ in groups if pts.size]
    image = np.ones((height, width, 3), dtype=np.uint8) * 12
    if not points:
        return _labeled(image, "WGS point cloud: none")
    all_pts = np.concatenate(points, axis=0)
    xy = all_pts[:, :2]
    lo = np.percentile(xy, 1, axis=0)
    hi = np.percentile(xy, 99, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    counts = []
    for name, pts, color in groups:
        if not pts.size:
            counts.append(f"{name}=0")
            continue
        uv = (pts[:, :2] - lo) / span
        px = np.clip((uv[:, 0] * (width - 1)).round().astype(np.int32), 0, width - 1)
        py = np.clip(((1.0 - uv[:, 1]) * (height - 1)).round().astype(np.int32), 0, height - 1)
        for x, y in zip(px, py):
            cv2.circle(image, (int(x), int(y)), 1, color, thickness=-1, lineType=cv2.LINE_AA)
        counts.append(f"{name}={pts.shape[0]}")
    return _labeled(image, " | ".join(counts))


def _fit_inlier_mask(sapd: dict, side: str, count: int, device) -> torch.Tensor:
    fit_key = "fit_l" if side == "l" else "fit_r"
    fit = sapd.get(fit_key)
    if isinstance(fit, dict) and isinstance(fit.get("inlier_mask"), torch.Tensor):
        mask = fit["inlier_mask"].detach().bool().to(device=device)
        if mask.numel() == count:
            return mask
    return torch.ones(count, dtype=torch.bool, device=device)


def _draw_sparse_points(
    base: np.ndarray,
    uv: torch.Tensor | None,
    inliers: torch.Tensor | None,
    label: str,
    radius: int = 4,
) -> np.ndarray:
    image = base.copy()
    if not isinstance(uv, torch.Tensor) or uv.numel() == 0:
        return _labeled(image, f"{label}: no anchors")
    uv_cpu = uv.detach().float().cpu()
    if inliers is None:
        inliers_cpu = torch.ones(uv_cpu.shape[0], dtype=torch.bool)
    else:
        inliers_cpu = inliers.detach().bool().cpu()
        if inliers_cpu.numel() != uv_cpu.shape[0]:
            inliers_cpu = torch.ones(uv_cpu.shape[0], dtype=torch.bool)
    for point, keep in zip(uv_cpu, inliers_cpu):
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        color = (50, 230, 90) if bool(keep) else (235, 60, 50)
        cv2.circle(image, (x, y), radius, color, thickness=2, lineType=cv2.LINE_AA)
    text = f"{label}: {int(inliers_cpu.sum())}/{uv_cpu.shape[0]} inliers"
    return _labeled(image, text)


def _sparse_value_map(
    uv: torch.Tensor | None,
    values: torch.Tensor | None,
    height: int,
    width: int,
    label: str,
    cmap_name: str = "turbo",
) -> np.ndarray:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    if not isinstance(uv, torch.Tensor) or not isinstance(values, torch.Tensor) or uv.numel() == 0:
        return _labeled(image, f"{label}: none")
    uv_cpu = uv.detach().float().cpu()
    values_cpu = values.detach().float().cpu().view(-1)
    count = min(uv_cpu.shape[0], values_cpu.numel())
    if count == 0:
        return _labeled(image, f"{label}: none")
    vals = values_cpu[:count].numpy()
    v_min = float(np.nanmin(vals))
    v_max = float(np.nanmax(vals))
    norm = np.zeros_like(vals, dtype=np.float32) if v_max - v_min < 1e-8 else (vals - v_min) / (v_max - v_min)
    colors = (cm.get_cmap(cmap_name)(np.clip(norm, 0.0, 1.0))[:, :3] * 255).astype(np.uint8)
    for point, color in zip(uv_cpu[:count], colors):
        x = int(round(float(point[0])))
        y = int(round(float(point[1])))
        if 0 <= x < width and 0 <= y < height:
            cv2.circle(image, (x, y), 4, tuple(int(c) for c in color.tolist()), thickness=-1, lineType=cv2.LINE_AA)
    return _labeled(image, f"{label} {v_min:.3f}~{v_max:.3f}")


def _panel_row(*images: np.ndarray, height: int, width: int) -> np.ndarray:
    return np.concatenate([_resize_to(image, height, width) for image in images], axis=1)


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

        tri = sapd.get("triangulation", {}) if isinstance(sapd.get("triangulation"), dict) else {}
        uv_l = tri.get("uv_i")
        uv_r = tri.get("uv_j")
        count_l = int(uv_l.shape[0]) if isinstance(uv_l, torch.Tensor) else 0
        count_r = int(uv_r.shape[0]) if isinstance(uv_r, torch.Tensor) else 0
        inlier_mask_l = _fit_inlier_mask(sapd, "l", count_l, uv_l.device if isinstance(uv_l, torch.Tensor) else lm["img"].device)
        inlier_mask_r = _fit_inlier_mask(sapd, "r", count_r, uv_r.device if isinstance(uv_r, torch.Tensor) else rm["img"].device)
        anchor_l = _draw_sparse_points(img_l_vis, uv_l, inlier_mask_l, "L sparse anchors")
        anchor_r = _draw_sparse_points(img_r_vis, uv_r, inlier_mask_r, "R sparse anchors")
        z_l = tri.get("z_i")
        z_r = tri.get("z_j")
        reproj_error = tri.get("reproj_error")
        z_l_map = _sparse_value_map(uv_l, z_l, height, width, "L z_anchor")
        z_r_map = _sparse_value_map(uv_r, z_r, height, width, "R z_anchor")
        reproj_l_map = _sparse_value_map(uv_l, reproj_error, height, width, "reproj err L", cmap_name="hot")
        reproj_r_map = _sparse_value_map(uv_r, reproj_error, height, width, "reproj err R", cmap_name="hot")
        diag_sapd_anchors = _panel_row(anchor_l, anchor_r, z_l_map, z_r_map, reproj_l_map, reproj_r_map, height=height, width=width)

        pseudo_delta_l = data.get("final_depth_l", sapd.get("d_pseudo_l", data["metric_depth_l"])) - sapd.get("d_pseudo_l", data["metric_depth_l"])
        pseudo_delta_r = data.get("final_depth_r", sapd.get("d_pseudo_r", data["metric_depth_r"])) - sapd.get("d_pseudo_r", data["metric_depth_r"])
        diag_sapd_depth = _panel_row(
            _depth_to_color(sapd.get("d_pseudo_l", data["metric_depth_l"]), label="pseudo_L"),
            _depth_to_color(data.get("final_depth_l", sapd.get("d_pseudo_l", data["metric_depth_l"])), label="final_L"),
            _diff_to_color(pseudo_delta_l, label="final-pseudo L"),
            _depth_to_color(sapd.get("d_pseudo_r", data["metric_depth_r"]), label="pseudo_R"),
            _depth_to_color(data.get("final_depth_r", sapd.get("d_pseudo_r", data["metric_depth_r"])), label="final_R"),
            _diff_to_color(pseudo_delta_r, label="final-pseudo R"),
            height=height,
            width=width,
        )
    else:
        cmp_sapd = np.ones((height, width, 3), dtype=np.uint8) * 255
        diag_sapd_anchors = cmp_sapd
        diag_sapd_depth = cmp_sapd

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
        raw_l = bgl.get("raw_delta_l", torch.zeros_like(data["final_depth_l"]))
        raw_r = bgl.get("raw_delta_r", torch.zeros_like(data["final_depth_r"]))
        sat_l = (torch.tanh(raw_l).abs() > 0.98).float()
        sat_r = (torch.tanh(raw_r).abs() > 0.98).float()
        diag_bgl_effect = _panel_row(
            _tensor_to_heatmap(raw_l, height, width, "raw_delta_L", "coolwarm"),
            _tensor_to_heatmap(raw_r, height, width, "raw_delta_R", "coolwarm"),
            _tensor_to_heatmap(bgl.get("delta_l", torch.zeros_like(data["final_depth_l"])), height, width, "bounded_delta_L", "coolwarm"),
            _tensor_to_heatmap(bgl.get("delta_r", torch.zeros_like(data["final_depth_r"])), height, width, "bounded_delta_R", "coolwarm"),
            _tensor_to_heatmap(bgl.get("ratio_l", torch.ones_like(data["final_depth_l"])), height, width, "ratio_L", "viridis"),
            _tensor_to_heatmap(bgl.get("ratio_r", torch.ones_like(data["final_depth_r"])), height, width, "ratio_R", "viridis"),
            _labeled(_mask_to_color(sat_l), f"sat_L {float(sat_l.mean()):.3f}"),
            _labeled(_mask_to_color(sat_r), f"sat_R {float(sat_r.mean()):.3f}"),
            height=height,
            width=width,
        )
    else:
        cmp_bgl = np.ones((height, width, 3), dtype=np.uint8) * 255
        diag_bgl_effect = cmp_bgl

    if "wgs" in data:
        wgs = data["wgs"]
        split_prior = _split_prior_to_mask(wgs.get("split_prior", torch.zeros(1, 1, height, width)))
        split_mask = wgs.get("split_mask", wgs.get("gamma"))
        if isinstance(split_mask, torch.Tensor):
            split_mask_np = _mask_vector_to_image(split_mask, height, width)
        else:
            split_mask_np = np.zeros((height, width, 3), dtype=np.uint8)
        child_opacity = _opacity_to_color(wgs.get("child_opacity", lm["opacity_maps"]), height, width)
        child_scale = _value_to_color(wgs.get("child_scale", lm["opacity_maps"][:, :1]), height, width, label="child_scale")
        reproj = _value_to_color(wgs.get("reprojection_residual", torch.zeros(1, 1, height, width)), height, width, label="reproj")
        split_prior_np = cv2.resize(split_prior[0, 0], (width, height), interpolation=cv2.INTER_LINEAR)
        split_prior_np = (cm.magma(split_prior_np)[:, :, :3] * 255).astype(np.uint8)
        split_mask_np = cv2.resize(split_mask_np, (width, height), interpolation=cv2.INTER_NEAREST)
        child_opacity = _resize_to(child_opacity, height, width)
        child_scale = _resize_to(child_scale, height, width)
        reproj = _resize_to(reproj, height, width)
        cmp_wgs = np.concatenate([
            _labeled(split_prior_np, "Split Prior"),
            _labeled(split_mask_np, "Gamma/Mask"),
            _labeled(reproj, "Reprojection Residual"),
            _labeled(child_opacity, "Child Opacity"),
            _labeled(child_scale, "Child Scale"),
        ], axis=1)

        components = wgs.get("split_components", {})
        if not isinstance(components, dict):
            components = {}
        gamma = wgs.get("gamma", split_mask if isinstance(split_mask, torch.Tensor) else torch.zeros(1, 1, height, width))
        diag_wgs_components = _panel_row(
            _tensor_to_heatmap(wgs.get("split_prior", torch.zeros(1, 1, height, width)), height, width, "split_prior", "magma"),
            _tensor_to_heatmap(components.get("feature", torch.zeros(1, 1, height, width)), height, width, "DA3 wavelet", "magma"),
            _tensor_to_heatmap(components.get("rgb", torch.zeros(1, 1, height, width)), height, width, "RGB Haar", "magma"),
            _tensor_to_heatmap(components.get("depth_gradient", torch.zeros(1, 1, height, width)), height, width, "depth guide off", "magma"),
            _tensor_to_heatmap(components.get("reprojection", torch.zeros(1, 1, height, width)), height, width, "reprojection", "magma"),
            _tensor_to_heatmap(gamma, height, width, "gamma", "viridis"),
            height=height,
            width=width,
        )
        parent_scale = lm.get("scale_maps", torch.ones_like(wgs.get("child_scale", torch.ones(1, 3, height, width))))
        parent_opacity = lm.get("opacity_maps", torch.ones_like(wgs.get("child_opacity", torch.ones(1, 1, height, width))))
        scale_ratio = wgs.get("child_scale", parent_scale)[:, :1] / parent_scale[:, :1].clamp_min(1e-8)
        opacity_delta = wgs.get("child_opacity", parent_opacity) - parent_opacity
        diag_wgs_effect = _panel_row(
            _tensor_to_heatmap(gamma, height, width, "gamma", "viridis"),
            _tensor_to_heatmap(scale_ratio, height, width, "scale ratio", "viridis"),
            _tensor_to_heatmap(opacity_delta, height, width, "opacity delta", "coolwarm"),
            _tensor_to_heatmap(wgs.get("child_scale", parent_scale)[:, :1], height, width, "mod scale", "viridis"),
            _tensor_to_heatmap(wgs.get("child_opacity", parent_opacity), height, width, "mod opacity", "viridis"),
            _tensor_to_heatmap(wgs.get("reprojection_residual", torch.zeros(1, 1, height, width)), height, width, "reproj residual", "hot"),
            height=height,
            width=width,
        )
        parent_density = _valid_density_map(data, height, width)
        split_density = _split_density_map(wgs, height, width)
        gaussian_density = _gaussian_density_map(data, wgs, height, width)
        diag_wgs_density = _panel_row(
            _tensor_to_heatmap(wgs.get("split_prior", torch.zeros(1, 1, height, width)), height, width, "wavelet split prior", "magma"),
            _tensor_to_heatmap(wgs.get("p_split", wgs.get("split_prior", torch.zeros(1, 1, height, width))), height, width, "split probability", "magma"),
            _labeled(_mask_vector_to_image(wgs.get("split_mask", torch.zeros(1, height * width)), height, width), "selected split mask"),
            _tensor_to_heatmap(parent_density, height, width, "parent density", "viridis"),
            _tensor_to_heatmap(split_density, height, width, "split density", "hot"),
            _tensor_to_heatmap(gaussian_density, height, width, "gaussian density", "turbo"),
            height=height,
            width=width,
        )
        diag_wgs_pointcloud = _panel_row(
            _pointcloud_xy_panel(data, wgs, height, width),
            _tensor_to_heatmap(gaussian_density, height, width, "gaussian density", "turbo"),
            _tensor_to_heatmap(split_density, height, width, "split density", "hot"),
            height=height,
            width=width,
        )
    else:
        cmp_wgs = np.ones((height, width, 3), dtype=np.uint8) * 255
        diag_wgs_components = cmp_wgs
        diag_wgs_effect = cmp_wgs
        diag_wgs_density = cmp_wgs
        diag_wgs_pointcloud = cmp_wgs

    return {
        "overview": overview,
        "cmp_sapd": cmp_sapd,
        "cmp_bgl": cmp_bgl,
        "cmp_wgs": cmp_wgs,
        "diag_sapd_anchors": diag_sapd_anchors,
        "diag_sapd_depth": diag_sapd_depth,
        "diag_bgl_effect": diag_bgl_effect,
        "diag_wgs_components": diag_wgs_components,
        "diag_wgs_effect": diag_wgs_effect,
        "diag_wgs_density": diag_wgs_density,
        "diag_wgs_pointcloud": diag_wgs_pointcloud,
    }

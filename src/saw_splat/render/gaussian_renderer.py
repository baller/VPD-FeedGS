from __future__ import annotations

import torch


def pack_parent_gaussians(data: dict) -> dict:
    batch_size = data["lmain"]["img"].shape[0]
    xyz_list = []
    rgb_list = []
    rot_list = []
    scale_list = []
    opacity_list = []
    valid_list = []

    for view in ["lmain", "rmain"]:
        valid = data[view]["pts_valid"].bool()
        xyz = data[view]["xyz"]
        rgb = data[view]["img"].permute(0, 2, 3, 1).view(batch_size, -1, 3)
        rot = data[view]["rot_maps"].permute(0, 2, 3, 1).view(batch_size, -1, 4)
        scale = data[view]["scale_maps"].permute(0, 2, 3, 1).view(batch_size, -1, 3)
        opacity = data[view]["opacity_maps"].permute(0, 2, 3, 1).view(batch_size, -1, 1)

        xyz_list.append(xyz[valid].view(batch_size, -1, 3))
        rgb_list.append((rgb[valid].view(batch_size, -1, 3) * 0.5 + 0.5).clamp(0.0, 1.0))
        rot_list.append(rot[valid].view(batch_size, -1, 4))
        scale_list.append(scale[valid].view(batch_size, -1, 3))
        opacity_list.append(opacity[valid].view(batch_size, -1, 1))
        valid_list.append(torch.ones(batch_size, xyz[valid].view(batch_size, -1, 3).shape[1], dtype=torch.bool, device=xyz.device))

    return {
        "xyz": torch.cat(xyz_list, dim=1),
        "rgb": torch.cat(rgb_list, dim=1),
        "rotation": torch.cat(rot_list, dim=1),
        "scale": torch.cat(scale_list, dim=1),
        "opacity": torch.cat(opacity_list, dim=1),
        "valid": torch.cat(valid_list, dim=1),
    }


def concat_children(parent_pack: dict, child_pack: dict) -> dict:
    merged = {}
    for key in ["xyz", "rgb", "rotation", "scale", "opacity", "valid"]:
        if key not in parent_pack:
            continue
        if key not in child_pack or child_pack[key].shape[1] == 0:
            merged[key] = parent_pack[key]
        elif key == "valid":
            merged[key] = torch.cat([parent_pack[key], child_pack[key]], dim=1)
        else:
            merged[key] = torch.cat([parent_pack[key], child_pack[key]], dim=1)
    return merged


def render_gaussians(data: dict, gaussian_pack: dict, bg_color) -> dict:
    from third_party.gaussian_renderer import render

    batch_size = data["lmain"]["img"].shape[0]
    rendered = []
    bg_color = torch.as_tensor(bg_color, device=data["lmain"]["img"].device, dtype=data["lmain"]["img"].dtype)
    for idx in range(batch_size):
        render_i = render(
            data,
            idx,
            gaussian_pack["xyz"][idx],
            gaussian_pack["rgb"][idx],
            gaussian_pack["rotation"][idx],
            gaussian_pack["scale"][idx],
            gaussian_pack["opacity"][idx],
            bg_color=bg_color,
        )
        rendered.append(render_i.unsqueeze(0))
    data["novel_view"]["img_pred"] = torch.cat(rendered, dim=0)
    return data

from __future__ import annotations

import torch

from third_party.gaussian_renderer import render


def pts2render_cags(
    data: dict,
    bg_color: list[float] = [0.0, 0.0, 0.0],
    min_opacity: float = 0.01,
    use_mask: bool = True,
) -> dict:
    """Render parent Gaussians plus CAGS child Gaussians from lmain/rmain."""
    batch = data["lmain"]["img"].shape[0]
    render_list = []
    for idx in range(batch):
        xyz_all, rgb_all, rot_all, scale_all, opacity_all = [], [], [], [], []
        for view in ("lmain", "rmain"):
            v = data[view]
            height, width = v["img"].shape[-2:]
            valid = v["pts_valid"][idx].bool()
            if use_mask and "mask" in v:
                mask = v["mask"][idx]
                if mask.shape[0] == 3:
                    mask = mask.mean(dim=0, keepdim=True)
                valid = valid & (mask.reshape(-1) > 0.5)

            xyz = v["xyz"][idx]
            rgb = v["img"][idx].permute(1, 2, 0).reshape(height * width, 3) * 0.5 + 0.5
            rot = v["rot"][idx]
            scale = v["scale"][idx]
            opacity = v["opacity"][idx]
            if min_opacity > 0:
                valid = valid & (opacity[:, 0] > min_opacity)
            xyz_all.append(xyz[valid])
            rgb_all.append(rgb[valid])
            rot_all.append(rot[valid])
            scale_all.append(scale[valid])
            opacity_all.append(opacity[valid])

            if "sub_xyz" not in v:
                continue
            sub_valid = v["sub_valid"][idx].bool()
            sub_opacity = v["sub_opacity"][idx]
            if min_opacity > 0:
                sub_valid = sub_valid & (sub_opacity[:, 0] > min_opacity)
            xyz_all.append(v["sub_xyz"][idx][sub_valid])
            rgb_all.append(v["sub_rgb"][idx][sub_valid])
            rot_all.append(v["sub_rot"][idx][sub_valid])
            scale_all.append(v["sub_scale"][idx][sub_valid])
            opacity_all.append(sub_opacity[sub_valid])

        rendered = render(
            data,
            idx,
            torch.cat(xyz_all, dim=0),
            torch.cat(rgb_all, dim=0),
            torch.cat(rot_all, dim=0),
            torch.cat(scale_all, dim=0),
            torch.cat(opacity_all, dim=0),
            bg_color=bg_color,
        )
        render_list.append(rendered.unsqueeze(0))
    data["novel_view"]["img_pred"] = torch.cat(render_list, dim=0)
    return data

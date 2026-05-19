from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def test_default_ablation_plan_contains_representative_variants():
    from validate_module_17_ablation_real import build_ablation_plan

    plan = build_ablation_plan(full=False)
    names = [case["name"] for case in plan]

    assert names == [
        "sapd_none_scale_mlp",
        "sapd_raw_da3",
        "sapd_affine_inverse_depth",
        "bgl_no_residual",
        "bgl_bounded_010",
        "wgs_none",
        "wgs_dual_wavelet_topk",
        "wgs_learned_split",
    ]


def test_full_ablation_plan_expands_all_requested_groups():
    from validate_module_17_ablation_real import build_ablation_plan

    names = {case["name"] for case in build_ablation_plan(full=True)}

    assert {
        "sapd_affine_depth",
        "bgl_bounded_005",
        "bgl_bounded_020",
        "wgs_image_gradient",
        "wgs_depth_wavelet",
        "wgs_feature_wavelet",
    }.issubset(names)


def test_safe_float_handles_missing_and_tensor_like_values():
    from validate_module_17_ablation_real import safe_float

    class TensorLike:
        def detach(self):
            return self

        def cpu(self):
            return self

        def item(self):
            return 1.25

    assert safe_float(None) is None
    assert safe_float("bad") is None
    assert safe_float(TensorLike()) == 1.25


def test_script_exports_overview_name_and_json_fields():
    from validate_module_17_ablation_real import build_ablation_plan

    plan = build_ablation_plan(full=False)
    assert len(plan) == 8
    assert plan[0]["name"] == "sapd_none_scale_mlp"

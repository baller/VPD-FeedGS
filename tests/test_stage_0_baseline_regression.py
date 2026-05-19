from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def test_stage0_artifact_names_and_case_labels():
    from validate_stage_0_baseline_real import build_stage0_summary_cases

    cases = build_stage0_summary_cases()
    names = [case["name"] for case in cases]

    assert names == [
        "baseline_render",
        "baseline_depth",
        "baseline_geom",
    ]
    assert all(case["group"] == "baseline" for case in cases)

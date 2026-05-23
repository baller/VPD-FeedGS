from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_bounded_log_depth_residual_limits_ratio():
    from saw_splat.bgl.bounded_residual import BoundedLogDepthResidual

    module = BoundedLogDepthResidual(delta_max=0.10)
    d_pseudo = torch.ones(1, 1, 2, 2)
    raw_delta = torch.tensor([[[[-100.0, 0.0], [100.0, 10.0]]]])

    result = module(d_pseudo, raw_delta)

    assert result["d_final"].shape == d_pseudo.shape
    assert result["delta"].shape == raw_delta.shape
    assert result["ratio"].shape == d_pseudo.shape
    assert torch.all(result["delta"] <= 0.1001)
    assert torch.all(result["delta"] >= -0.1001)
    assert torch.all(result["ratio"] <= torch.exp(torch.tensor(0.1001)))
    assert torch.all(result["ratio"] >= torch.exp(torch.tensor(-0.1001)))
    assert torch.allclose(result["d_final"], d_pseudo * result["ratio"])


def test_bounded_log_depth_residual_rejects_nonpositive_depth():
    from saw_splat.bgl.bounded_residual import BoundedLogDepthResidual

    module = BoundedLogDepthResidual(delta_max=0.10)
    d_pseudo = torch.tensor([[[[1.0, 0.0]]]])
    raw_delta = torch.zeros_like(d_pseudo)

    try:
        module(d_pseudo, raw_delta)
    except ValueError as exc:
        assert "positive" in str(exc)
    else:
        raise AssertionError("expected nonpositive d_pseudo to be rejected")


def test_bgl_delta_schedule_matches_warmup_and_tightening_plan():
    from saw_splat.bgl.bounded_residual import BGLDeltaSchedule

    schedule = BGLDeltaSchedule(
        enable_step=5000,
        end_step=15000,
        start_delta=0.30,
        end_delta=0.10,
    )

    assert schedule.value_at(0) == 0.0
    assert schedule.value_at(4999) == 0.0
    assert schedule.value_at(5000) == 0.30
    assert schedule.value_at(10000) == 0.20
    assert schedule.value_at(15000) == 0.10
    assert schedule.value_at(25000) == 0.10


if __name__ == "__main__":
    test_bounded_log_depth_residual_limits_ratio()
    test_bounded_log_depth_residual_rejects_nonpositive_depth()
    test_bgl_delta_schedule_matches_warmup_and_tightening_plan()
    print("bounded residual tests ok")

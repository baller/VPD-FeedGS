from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_get_projection_matrix_accepts_numpy_intrinsics():
    from vpd_feedgs.graphics_utils import getProjectionMatrix

    K = np.array([[1000.0, 0.0, 512.0], [0.0, 1000.0, 512.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    P = getProjectionMatrix(0.1, 100.0, 1.0, 1.0, K, 1024, 1024)

    assert isinstance(P, torch.Tensor)
    assert P.shape == (4, 4)
    assert torch.isfinite(P).all()


if __name__ == "__main__":
    test_get_projection_matrix_accepts_numpy_intrinsics()
    print("graphics utils tests ok")

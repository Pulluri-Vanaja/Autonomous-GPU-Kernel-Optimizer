
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vector_add import vector_add


@pytest.mark.parametrize(
    "N",
    [1, 4, 255, 256, 257, 10000, 1000000]
)
def test_vector_add(N):

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    result = vector_add(A, B)
    expected = A + B

    assert torch.allclose(
        result,
        expected,
        rtol=1e-5,
        atol=1e-5
    ), f"Vector addition failed for input size {N}"

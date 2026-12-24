
import torch
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elementwise_multiply import elementwise_multiply


@pytest.mark.parametrize("N", [1000, 100000, 1000000, 4000000])
def test_large_input_multiplication(N):
    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    result = elementwise_multiply(A, B)
    expected = A * B

    assert torch.allclose(
        result, expected, rtol=1e-5, atol=1e-5
    ), f"Multiplication failed for input size {N}"

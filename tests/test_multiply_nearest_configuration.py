
import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elementwise_multiply import elementwise_multiply


def test_multiply_new_configuration():
    N = 100000

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    result = elementwise_multiply(A, B)
    expected = A * B

    assert torch.allclose(
        result, expected, rtol=1e-5, atol=1e-5
    ), f"Multiplication failed for input size {N}"


import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vector_add import vector_add


def test_vector_add_new_configuration():
    N = 700000

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    result = vector_add(A, B)
    expected = A + B

    assert torch.allclose(
        result, expected, rtol=1e-5, atol=1e-5
    ), f"Vector addition failed for input size {N}"

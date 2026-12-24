
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.elementwise_multiply import elementwise_multiply


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float16,
        torch.float32,
        torch.float64,
        torch.int32,
        torch.int64
    ]
)
def test_multiply_supported_dtypes(dtype):

    A = torch.tensor([2, 3], device="cuda", dtype=dtype)
    B = torch.tensor([4, 5], device="cuda", dtype=dtype)

    result = elementwise_multiply(A, B, block_size=128)

    expected = A * B

    assert torch.equal(result, expected), (
        f"Multiplication failed for dtype {dtype}"
    )


def test_multiply_rejects_unsupported_bool_dtype():

    A = torch.tensor([True, False], device="cuda")
    B = torch.tensor([False, True], device="cuda")

    with pytest.raises(TypeError):
        elementwise_multiply(A, B)

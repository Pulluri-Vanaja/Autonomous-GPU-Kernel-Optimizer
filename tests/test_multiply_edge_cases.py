import torch
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elementwise_multiply import elementwise_multiply


# 1. Test different input shapes
def test_different_shapes():
    A = torch.randn(10, device="cuda")
    B = torch.randn(5, device="cuda")

    try:
        elementwise_multiply(A, B)
        assert False, "Expected ValueError for different shapes"
    except ValueError:
        print("Different shapes validation passed!")


# 2. Test different data types
def test_different_dtypes():
    A = torch.randn(10, device="cuda", dtype=torch.float32)
    B = torch.randn(10, device="cuda", dtype=torch.float64)

    try:
        elementwise_multiply(A, B)
        assert False, "Expected ValueError for different data types"
    except ValueError:
        print("Different data types validation passed!")


# 3. Test empty tensors
def test_empty_tensors():
    A = torch.empty(0, device="cuda")
    B = torch.empty(0, device="cuda")

    result = elementwise_multiply(A, B)

    assert result.numel() == 0
    assert result.shape == A.shape

    print("Empty tensor test passed!")


# 4. Test a single element
def test_single_element():
    A = torch.tensor([5.0], device="cuda")
    B = torch.tensor([4.0], device="cuda")

    result = elementwise_multiply(A, B)

    assert torch.allclose(result, A * B)

    print("Single element test passed!")

def test_different_devices():
    A = torch.randn(10, device="cuda")
    B = torch.randn(10, device="cpu")

    try:
        elementwise_multiply(A, B)
        assert False, "Expected ValueError for different devices"
    except ValueError:
        print("Different devices validation passed!")


# Run all tests
if __name__ == "__main__":
    test_different_shapes()
    test_different_dtypes()
    test_empty_tensors()
    test_single_element()
    test_different_devices()

    print("\nAll multiplication edge-case tests passed!")
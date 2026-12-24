import torch
import sys
from pathlib import Path
import triton

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elementwise_multiply import elementwise_multiply

sizes = [1000, 100000, 1000000, 4000000]

# Use the block sizes already selected by your tuning experiments
best_blocks = {
    1000: 1024,
    100000: 1024,
    1000000: 512,
    4000000: 512
}

print("GPU:", torch.cuda.get_device_name(0))
print("\nPyTorch vs Triton Multiplication Benchmark")
print("=" * 65)

for N in sizes:

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    block_size = best_blocks[N]

    # Warm-up
    for _ in range(10):
        pytorch_result = A * B
        triton_result = elementwise_multiply(
            A, B, block_size=block_size
        )

    torch.cuda.synchronize()

    # PyTorch benchmark
    pytorch_time = triton.testing.do_bench(
        lambda: A * B,
        warmup=20,
        rep=50
    )

    # Triton benchmark with explicit block size
    triton_time = triton.testing.do_bench(
        lambda: elementwise_multiply(
            A, B, block_size=block_size
        ),
        warmup=20,
        rep=50
    )

    torch.cuda.synchronize()

    correct = torch.allclose(
        triton_result,
        pytorch_result,
        rtol=1e-5,
        atol=1e-5
    )

    speedup = pytorch_time / triton_time

    print(f"\nInput size: {N:,}")
    print(f"Block size: {block_size}")
    print(f"PyTorch time: {pytorch_time:.6f} ms")
    print(f"Triton time:  {triton_time:.6f} ms")
    print(f"Speedup:      {speedup:.3f}x")
    print(f"Correct:      {correct}")

print("\nBenchmark completed!")
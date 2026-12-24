import torch
import triton
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elementwise_multiply import elementwise_multiply

BLOCK_SIZES = [128, 256, 512, 1024]
INPUT_SIZES = [1000, 100000, 1000000, 4000000]

print("GPU:", torch.cuda.get_device_name(0))
print("\nBlock Size Performance Comparison")
print("=" * 65)

for N in INPUT_SIZES:

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    results = []

    print(f"\nInput size: {N:,}")
    print("-" * 50)

    for block_size in BLOCK_SIZES:

        # Warm-up
        for _ in range(5):
            result = elementwise_multiply(
                A, B, block_size=block_size
            )

        torch.cuda.synchronize()

        # Benchmark
        avg_time = triton.testing.do_bench(
            lambda: elementwise_multiply(
                A, B, block_size=block_size
            ),
            warmup=20,
            rep=50
        )

        correct = torch.allclose(
            result,
            A * B,
            rtol=1e-5,
            atol=1e-5
        )

        results.append((block_size, avg_time))

        print(
            f"Block: {block_size:4} | "
            f"Time: {avg_time:.6f} ms | "
            f"Correct: {correct}"
        )

    best_block, best_time = min(results, key=lambda x: x[1])

    print(f"\nBest block size: {best_block}")
    print(f"Best time: {best_time:.6f} ms")

print("\nBlock size comparison completed!")

import torch
import triton
import sys
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from elementwise_multiply import elementwise_multiply

INPUT_SIZES = [1000, 100000, 1000000, 4000000]
BLOCK_SIZES = [128, 256, 512, 1024]

WARMUP_ITERATIONS = 20
BENCHMARK_ROUNDS = 5
REPETITIONS = 50

print("GPU:", torch.cuda.get_device_name(0))
print("\nRobust PyTorch vs Triton Multiplication Benchmark")
print("=" * 75)

for N in INPUT_SIZES:

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    reference = A * B

    def pytorch_operation():
        return A * B

    # Warm up PyTorch
    for _ in range(WARMUP_ITERATIONS):
        pytorch_result = pytorch_operation()

    torch.cuda.synchronize()

    # PyTorch correctness
    pytorch_correct = torch.allclose(
        pytorch_result,
        reference,
        rtol=1e-5,
        atol=1e-5
    )

    pytorch_times = []

    for _ in range(BENCHMARK_ROUNDS):
        elapsed = triton.testing.do_bench(
            pytorch_operation,
            warmup=20,
            rep=REPETITIONS
        )
        pytorch_times.append(elapsed)

    pytorch_median = statistics.median(pytorch_times)

    print(f"\nInput size: {N:,}")
    print("-" * 65)
    print(f"PyTorch median: {pytorch_median:.6f} ms")
    print(f"PyTorch correct: {pytorch_correct}")

    triton_results = []

    for block_size in BLOCK_SIZES:

        def triton_operation():
            return elementwise_multiply(
                A, B, block_size=block_size
            )

        # Warm up Triton
        for _ in range(WARMUP_ITERATIONS):
            triton_result = triton_operation()

        torch.cuda.synchronize()

        # Correctness before benchmarking
        correct = torch.allclose(
            triton_result,
            reference,
            rtol=1e-5,
            atol=1e-5
        )

        if not correct:
            print(
                f"Block {block_size:4} | "
                "Correct: False | Skipped"
            )
            continue

        round_times = []

        for _ in range(BENCHMARK_ROUNDS):
            elapsed = triton.testing.do_bench(
                triton_operation,
                warmup=20,
                rep=REPETITIONS
            )
            round_times.append(elapsed)

        triton_median = statistics.median(round_times)

        speedup = pytorch_median / triton_median

        triton_results.append(
            (block_size, triton_median, speedup)
        )

        print(
            f"Block: {block_size:4} | "
            f"Triton: {triton_median:.6f} ms | "
            f"Speedup: {speedup:.3f}x | "
            f"Correct: {correct}"
        )

    if triton_results:

        best = min(triton_results, key=lambda x: x[1])

        print("\nBest Triton configuration:")
        print(f"Block size: {best[0]}")
        print(f"Triton time: {best[1]:.6f} ms")
        print(f"Speedup vs PyTorch: {best[2]:.3f}x")

print("\nPyTorch vs Triton benchmark completed!")

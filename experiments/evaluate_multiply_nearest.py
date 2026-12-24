
import torch
import triton
import sys
from pathlib import Path

# Project paths
ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from elementwise_multiply import elementwise_multiply
from experiment_db import get_nearest_configuration


# GPU information
GPU_NAME = torch.cuda.get_device_name(0)

INPUT_SIZES = [40000, 80000, 150000, 300000, 500000]
BLOCK_SIZES = [128, 256, 512, 1024]

print("GPU:", GPU_NAME)
print("\nNearest Configuration Evaluation")
print("=" * 70)


# Evaluate each input size
for N in INPUT_SIZES:

    print(f"\nInput size: {N:,}")

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    # 1. Find nearest saved configuration
    nearest = get_nearest_configuration(
        operation="elementwise_multiply",
        input_size=N,
        gpu_name=GPU_NAME
    )

    if nearest:

        nearest_size, optimizer_block, saved_time = nearest

        print(f"Nearest saved size: {nearest_size:,}")
        print(f"Optimizer block size: {optimizer_block}")

    else:

        print("No suitable nearest configuration found.")
        optimizer_block = None

    # 2. Benchmark all block sizes
    results = []

    for block in BLOCK_SIZES:

        avg_time = triton.testing.do_bench(
            lambda: elementwise_multiply(
                A, B, block_size=block
            ),
            warmup=20,
            rep=50
        )

        results.append((block, avg_time))

    # 3. Display individual block timings
    print("\nIndividual block timings:")

    for block, avg_time in results:

        print(
            f"Block: {block:4} | "
            f"Time: {avg_time:.6f} ms"
        )

    # 4. Find actual best block
    actual_best_block, actual_best_time = min(
        results,
        key=lambda x: x[1]
    )

    print(f"\nBenchmark winner: {actual_best_block}")
    print(f"Best time: {actual_best_time:.6f} ms")

    # 5. Compare optimizer performance
    if optimizer_block is not None:

        optimizer_time = dict(results)[optimizer_block]

        match = optimizer_block == actual_best_block

        penalty = (
            (optimizer_time - actual_best_time)
            / actual_best_time
        ) * 100

        print(f"\nOptimizer block: {optimizer_block}")
        print(f"Optimizer time: {optimizer_time:.6f} ms")
        print(f"Decision match: {match}")
        print(f"Performance penalty: {penalty:.2f}%")

    else:

        print("\nNo saved configuration to evaluate.")

    print("-" * 70)

print("\nNearest configuration evaluation completed!")


import torch
import triton
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from elementwise_multiply import elementwise_multiply
from experiment_db import (
    get_best_configuration,
    get_nearest_configuration
)


GPU_NAME = torch.cuda.get_device_name(0)

INPUT_SIZES = [40000, 80000, 150000, 300000, 500000]
BLOCK_SIZES = [128, 256, 512, 1024]

print("GPU:", GPU_NAME)
print("\nOptimizer Decision Evaluation")
print("=" * 75)


for N in INPUT_SIZES:

    print(f"\nInput size: {N:,}")

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    # 1. Benchmark all block sizes
    benchmark_results = []

    for block in BLOCK_SIZES:

        avg_time = triton.testing.do_bench(
            lambda: elementwise_multiply(
                A, B, block_size=block
            ),
            warmup=20,
            rep=50
        )

        benchmark_results.append((block, avg_time))

    actual_best_block, actual_best_time = min(
        benchmark_results,
        key=lambda x: x[1]
    )

    # 2. Check exact saved configuration first
    exact = get_best_configuration(
        operation="elementwise_multiply",
        input_size=N,
        gpu_name=GPU_NAME
    )

    nearest_size = None
    normalized_score = None

    if exact:

        optimizer_block = exact[0]
        selection_type = "Exact"

    else:

        # 3. If exact configuration is unavailable,
        #    search for a suitable nearest configuration
        nearest = get_nearest_configuration(
            operation="elementwise_multiply",
            input_size=N,
            gpu_name=GPU_NAME
        )

        if nearest:

            nearest_size, optimizer_block, normalized_score = nearest
            selection_type = "Nearest"

        else:

            optimizer_block = None
            selection_type = "No saved configuration"

    # 4. Display benchmark results
    print("\nIndividual benchmark timings:")

    for block, avg_time in benchmark_results:

        print(
            f"Block: {block:4} | "
            f"Time: {avg_time:.6f} ms"
        )

    print("\nOptimizer Evaluation")
    print("-" * 45)

    print(f"Benchmark winner: {actual_best_block}")
    print(f"Best benchmark time: {actual_best_time:.6f} ms")
    print(f"Optimizer choice: {optimizer_block}")
    print(f"Selection type: {selection_type}")

    if selection_type == "Nearest":

        print(f"Nearest saved input size: {nearest_size:,}")
        print(f"Normalized score: {normalized_score:.4f}")

    # 5. Compare optimizer decision with benchmark winner
    if optimizer_block is not None:

        if optimizer_block not in dict(benchmark_results):

            print("Warning: Selected block was not benchmarked.")
            print("Decision comparison skipped.")

        else:

            optimizer_time = dict(benchmark_results)[optimizer_block]

            match = optimizer_block == actual_best_block

            penalty = (
                (optimizer_time - actual_best_time)
                / actual_best_time
            ) * 100

            print(f"Decision match: {match}")
            print(f"Optimizer execution time: {optimizer_time:.6f} ms")
            print(f"Performance penalty: {penalty:.2f}%")

    else:

        print("Decision match: Not available")
        print("Performance penalty: Not available")

    print("=" * 75)


print("\nOptimizer decision evaluation completed!")

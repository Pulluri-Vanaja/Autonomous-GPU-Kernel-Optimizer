import torch
import triton
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from elementwise_multiply import elementwise_multiply
from experiment_db import get_best_configuration, get_nearest_configuration


GPU_NAME = torch.cuda.get_device_name(0)

INPUT_SIZES = [40000, 80000, 150000, 300000, 500000]
BLOCK_SIZES = [128, 256, 512, 1024]

print("GPU:", GPU_NAME)
print("\nOptimizer Decision Evaluation")
print("=" * 70)

for N in INPUT_SIZES:

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    # 1. Find the best block size through direct benchmarking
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

    # 2. Ask optimizer for its saved configuration
    exact = get_best_configuration(
        operation="elementwise_multiply",
        input_size=N,
        gpu_name=GPU_NAME
    )

    if exact:
        optimizer_block = exact[0]
        selection_type = "Exact"
    else:
        nearest = get_nearest_configuration(
            operation="elementwise_multiply",
            input_size=N,
            gpu_name=GPU_NAME
        )

        if nearest:
            optimizer_block = nearest[1]
            selection_type = "Nearest"
        else:
            optimizer_block = None
            selection_type = "No saved config"

    # 3. Compare the selections
    print(f"\nInput size: {N:,}")
    print(f"Benchmark winner: {actual_best_block}")
    print(f"Optimizer choice: {optimizer_block}")
    print(f"Selection type: {selection_type}")

    if optimizer_block is not None:
        match = optimizer_block == actual_best_block
        print(f"Decision match: {match}")
    else:
        print("Decision match: Not available")

print("\nOptimizer evaluation completed!")
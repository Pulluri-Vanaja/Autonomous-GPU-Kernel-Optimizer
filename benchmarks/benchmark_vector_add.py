
import sys
from pathlib import Path

import torch
import triton.testing

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vector_add import vector_add


def benchmark():

    sizes = [1024, 10000, 100000, 1000000, 4000000]

    print("\nGPU:", torch.cuda.get_device_name(0))
    print("\nVector Addition Benchmark")
    print("-" * 75)

    print(
        f"{'Size':>12} | {'PyTorch (ms)':>15} | "
        f"{'Triton (ms)':>15} | {'Speedup':>10}"
    )

    print("-" * 75)

    for n in sizes:

        A = torch.randn(n, device="cuda")
        B = torch.randn(n, device="cuda")

        # Warm-up both implementations
        for _ in range(10):
            torch_result = A + B
            triton_result = vector_add(A, B)

        torch.cuda.synchronize()

        # Benchmark PyTorch
        torch_time = triton.testing.do_bench(
            lambda: A + B
        )

        # Benchmark Triton
        triton_time = triton.testing.do_bench(
            lambda: vector_add(A, B)
        )

        speedup = torch_time / triton_time

        print(
            f"{n:>12} | {torch_time:>15.6f} | "
            f"{triton_time:>15.6f} | {speedup:>9.2f}x"
        )


if __name__ == "__main__":
    benchmark()

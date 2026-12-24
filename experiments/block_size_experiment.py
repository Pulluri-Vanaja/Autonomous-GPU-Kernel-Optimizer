
import sys
from pathlib import Path

import torch
import triton.testing

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from vector_add import vector_add
from experiment_db import create_database, save_experiment


def run_experiment():

    create_database()

    gpu_name = torch.cuda.get_device_name(0)

    sizes = [10000, 100000, 1000000, 4000000]
    block_sizes = [128, 256, 512, 1024]

    print("GPU:", gpu_name)

    for n in sizes:

        A = torch.randn(n, device="cuda")
        B = torch.randn(n, device="cuda")

        print(f"\nInput size: {n}")
        print("-" * 55)

        best_time = float("inf")
        best_block = None

        # Test every block size
        for block_size in block_sizes:

            result = vector_add(A, B, block_size)

            torch.cuda.synchronize()

            is_correct = torch.allclose(result, A + B)

            if not is_correct:
                raise ValueError(
                    f"Incorrect result for block size {block_size}"
                )

            execution_time = triton.testing.do_bench(
                lambda: vector_add(A, B, block_size),
                warmup=50,
                rep=200
            )

            print(
                f"Block size: {block_size:4} | "
                f"Time: {execution_time:.6f} ms"
            )

            # Save each tested configuration
            save_experiment(
                operation="vector_add",
                input_size=n,
                block_size=block_size,
                execution_time_ms=execution_time,
                correctness=is_correct,
                gpu_name=gpu_name
            )

            if execution_time < best_time:
                best_time = execution_time
                best_block = block_size

        print(
            f"Best block size: {best_block} | "
            f"Best time: {best_time:.6f} ms"
        )


if __name__ == "__main__":
    run_experiment()

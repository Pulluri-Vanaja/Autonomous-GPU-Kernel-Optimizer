
import torch

from experiment_db import get_best_configuration

gpu_name = torch.cuda.get_device_name(0)

sizes = [10000, 100000, 1000000, 4000000]

print("\nAutomatically Selected Configurations")
print("-" * 65)

for size in sizes:

    best = get_best_configuration(
        operation="vector_add",
        input_size=size,
        gpu_name=gpu_name
    )

    if best is not None:

        block_size, execution_time = best

        print(
            f"Input: {size:>9} | "
            f"Best Block: {block_size:>4} | "
            f"Time: {execution_time:.6f} ms"
        )

    else:
        print(f"No valid experiment found for input size {size}")

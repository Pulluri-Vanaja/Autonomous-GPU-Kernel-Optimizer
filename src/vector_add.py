
import torch
import triton
import triton.language as tl
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))


# ==========================================
# 1. GPU KERNEL
# ==========================================

@triton.jit
def vector_add_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    # Identify the current GPU program position
    pid = tl.program_id(0)

    # Calculate the element index
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    # Prevent accessing elements outside the arrays
    mask = offsets < N

    # Read values from GPU memory
    a = tl.load(A_ptr + offsets, mask=mask)
    b = tl.load(B_ptr + offsets, mask=mask)

    # Perform addition
    c = a + b

    # Write the result back to GPU memory
    tl.store(C_ptr + offsets, c, mask=mask)


# ==========================================
# 2. AUTOMATIC BLOCK-SIZE TUNING
# ==========================================

def tune_block_size(A, B, N):

    from experiment_db import create_database, save_experiment
    import triton.testing

    create_database()

    gpu_name = torch.cuda.get_device_name(A.device)

    block_sizes = [128, 256, 512, 1024]

    best_block = None
    best_time = float("inf")

    print(f"\nNo saved configuration for input size {N}.")
    print("Starting automatic block-size tuning...")

    for block_size in block_sizes:

        C = torch.empty_like(A)

        grid = (triton.cdiv(N, block_size),)

        def run_kernel():
            vector_add_kernel[grid](
                A, B, C, N, block_size
            )

        # Step 1: Check correctness
        run_kernel()
        torch.cuda.synchronize()

        expected = A + B

        is_correct = torch.allclose(
            C, expected, rtol=1e-5, atol=1e-5
        )

        if not is_correct:
            print(f"Block size {block_size}: Incorrect")
            continue

        # Step 2: Run three benchmark measurements
        execution_times = []

        for run in range(3):

            execution_time = triton.testing.do_bench(
                run_kernel,
                warmup=20,
                rep=50
            )

            execution_times.append(execution_time)

        # Step 3: Calculate average execution time
        average_time = sum(execution_times) / len(execution_times)

        print(
            f"Block: {block_size:4} | "
            f"Average Time: {average_time:.6f} ms"
        )

        # Step 4: Save average result
        save_experiment(
            operation="vector_add",
            input_size=N,
            block_size=block_size,
            execution_time_ms=average_time,
            correctness=is_correct,
            gpu_name=gpu_name
        )

        # Step 5: Identify the fastest average
        if average_time < best_time:
            best_time = average_time
            best_block = block_size

    if best_block is None:
        raise RuntimeError(
            "No valid block-size configuration found."
        )

    print(f"Selected block size: {best_block}")
    print(f"Best average time: {best_time:.6f} ms")

    return best_block


# ==========================================
# 3. PYTHON WRAPPER
# ==========================================

def vector_add(A, B, block_size=None):

    N = A.numel()

    if N == 0:
        return torch.empty_like(A)

    if block_size is None:

        from experiment_db import (
            get_best_configuration,
            get_nearest_configuration
        )

        gpu_name = torch.cuda.get_device_name(A.device)

        # Step 1: Search for an exact input-size match
        best = get_best_configuration(
            operation="vector_add",
            input_size=N,
            gpu_name=gpu_name
        )

        if best is not None:

            block_size, execution_time = best

            print(
                f"Using exact-match block size: {block_size}"
            )

        else:

            # Step 2: Search for a nearby input size
            nearby = get_nearest_configuration(
                operation="vector_add",
                input_size=N,
                gpu_name=gpu_name
            )

            if nearby is not None:

                previous_size, block_size, execution_time = nearby

                print(
                    f"Reusing nearby configuration from size "
                    f"{previous_size}: block size {block_size}"
                )

            else:

                # Step 3: Tune if no suitable history exists
                block_size = tune_block_size(A, B, N)

    # Step 4: Execute the selected configuration
    C = torch.empty_like(A)

    grid = (triton.cdiv(N, block_size),)

    vector_add_kernel[grid](
        A, B, C, N, block_size
    )

    return C


# ==========================================
# 4. EXECUTION
# ==========================================

if __name__ == "__main__":

    A = torch.tensor(
        [10, 20, 30, 40],
        device="cuda",
        dtype=torch.float32
    )

    B = torch.tensor(
        [1, 2, 3, 4],
        device="cuda",
        dtype=torch.float32
    )

    result = vector_add(A, B)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Array A:", A)
    print("Array B:", B)
    print("Result:", result)

    expected = A + B

    print("Correct:", torch.allclose(result, expected))

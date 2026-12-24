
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
def multiply_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)

    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    mask = offsets < N

    a = tl.load(A_ptr + offsets, mask=mask)
    b = tl.load(B_ptr + offsets, mask=mask)

    c = a * b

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
    print("Starting multiplication block-size tuning...")

    for block_size in block_sizes:

        # Kernel execution and correctness
        try:
            C = torch.empty_like(A)

            grid = (triton.cdiv(N, block_size),)

            def run_kernel():
                multiply_kernel[grid](
                    A, B, C, N, block_size
                )

            run_kernel()
            torch.cuda.synchronize()

        except Exception as e:
            print(
                f"Block size {block_size} failed during execution: {e}"
            )
            continue

        expected = A * B

        is_correct = torch.allclose(
            C, expected, rtol=1e-5, atol=1e-5
        )

        if not is_correct:
            print(f"Block size {block_size}: Incorrect")
            continue

        # Three benchmark measurements
        execution_times = []

        try:
            for _ in range(3):

                execution_time = triton.testing.do_bench(
                    run_kernel,
                    warmup=20,
                    rep=50
                )

                execution_times.append(execution_time)

        except Exception as e:
            print(
                f"Block size {block_size} failed during benchmarking: {e}"
            )
            continue

        average_time = sum(execution_times) / len(execution_times)

        print(
            f"Block: {block_size:4} | "
            f"Average Time: {average_time:.6f} ms"
        )

        # Save experiment results
        save_experiment(
            operation="elementwise_multiply",
            input_size=N,
            block_size=block_size,
            execution_time_ms=average_time,
            correctness=is_correct,
            gpu_name=gpu_name
        )

        # Select best configuration
        if average_time < best_time:
            best_time = average_time
            best_block = block_size

    if best_block is None:
        raise RuntimeError(
            "No valid multiplication configuration found."
        )

    print(f"Selected block size: {best_block}")
    print(f"Best average time: {best_time:.6f} ms")

    return best_block


# ==========================================
# 3. PYTHON WRAPPER
# ==========================================

def elementwise_multiply(A, B, block_size=None):

    # Shape validation
    if A.shape != B.shape:
        raise ValueError("Input tensors must have the same shape.")

    # Device validation
    if A.device != B.device:
        raise ValueError("Input tensors must be on the same device.")

    # Dtype validation
    if A.dtype != B.dtype:
        raise ValueError("Input tensors must have the same dtype.")

    # Supported dtype validation
    supported_dtypes = (
        torch.float16,
        torch.float32,
        torch.float64,
        torch.int32,
        torch.int64
    )

    if A.dtype not in supported_dtypes:
        raise TypeError(
            f"Unsupported dtype: {A.dtype}. "
            f"Supported dtypes: {supported_dtypes}"
        )

    # CUDA validation
    if not A.is_cuda:
        raise ValueError("Input tensors must be CUDA tensors.")

    # Block-size validation
    if block_size is not None:

        supported_block_sizes = (128, 256, 512, 1024)

        if type(block_size) is not int:
            raise TypeError(
                f"Block size must be an integer. "
                f"Received: {type(block_size).__name__}"
            )
        if block_size not in supported_block_sizes:
            raise ValueError(
                f"Unsupported block size: {block_size}. "
                f"Supported block sizes: {supported_block_sizes}"
            )

    N = A.numel()

    # Empty tensor handling
    if N == 0:
        return torch.empty_like(A)

    # Configuration selection
    if block_size is None:

        from experiment_db import (
            get_best_configuration,
            get_nearest_configuration
        )

        gpu_name = torch.cuda.get_device_name(A.device)

        # 1. Exact configuration lookup
        best = get_best_configuration(
            operation="elementwise_multiply",
            input_size=N,
            gpu_name=gpu_name
        )

        if best is not None:

            block_size, execution_time = best

            print(
                f"Using exact-match block size: {block_size}"
            )

        else:

            # 2. Nearest configuration lookup
            nearby = get_nearest_configuration(
                operation="elementwise_multiply",
                input_size=N,
                gpu_name=gpu_name
            )

            if nearby is not None:

                previous_size, block_size, normalized_score = nearby

                print(
                    f"Reusing nearby configuration from size "
                    f"{previous_size}: block size {block_size}"
                )

            else:

                # 3. Automatic block-size tuning
                block_size = tune_block_size(A, B, N)

    # Execute selected Triton configuration
    C = torch.empty_like(A)

    grid = (triton.cdiv(N, block_size),)

    multiply_kernel[grid](
        A, B, C, N, block_size
    )

    return C


# ==========================================
# 4. EXECUTION
# ==========================================

if __name__ == "__main__":

    A = torch.tensor(
        [2, 3, 4],
        device="cuda",
        dtype=torch.float32
    )

    B = torch.tensor(
        [5, 6, 7],
        device="cuda",
        dtype=torch.float32
    )

    result = elementwise_multiply(A, B)

    print("GPU:", torch.cuda.get_device_name(0))
    print("Array A:", A)
    print("Array B:", B)
    print("Result:", result)

    expected = A * B

    print(
        "Correct:",
        torch.allclose(result, expected)
    )

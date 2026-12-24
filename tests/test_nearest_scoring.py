
import torch
import sys
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from experiment_db import get_nearest_configuration


def test_multiply_nearest_scoring():
    N = 80000
    gpu_name = torch.cuda.get_device_name(0)

    result = get_nearest_configuration(
        operation="elementwise_multiply",
        input_size=N,
        gpu_name=gpu_name
    )

    assert result is not None, (
        "No suitable nearest configuration found"
    )

    nearest_size, block_size, normalized_score = result

    assert block_size in [128, 256, 512, 1024]
    assert abs(nearest_size - N) / N <= 0.25
    assert math.isfinite(normalized_score)
    assert normalized_score >= 1.0

    print("Nearest input size:", nearest_size)
    print("Selected block size:", block_size)
    print("Normalized score:", normalized_score)

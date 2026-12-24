
import torch
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import vector_add as vector_add_module
from experiment_db import (
    get_best_configuration,
    get_nearest_configuration
)


def test_vector_add_nearest_configuration(monkeypatch):
    N = 12000
    gpu_name = torch.cuda.get_device_name(0)

    exact_config = get_best_configuration(
        "vector_add", N, gpu_name
    )

    nearest_config = get_nearest_configuration(
        "vector_add", N, gpu_name
    )

    assert exact_config is None, (
        "Expected no exact configuration for this test"
    )

    assert nearest_config is not None, (
        "No suitable nearest configuration found"
    )

    nearest_size, block_size, score = nearest_config

    def fail_if_tuning(*args, **kwargs):
        pytest.fail(
            "Optimizer started tuning instead of reusing "
            "the nearest saved configuration"
        )

    monkeypatch.setattr(
        vector_add_module, "tune_block_size", fail_if_tuning
    )

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    result = vector_add_module.vector_add(A, B)
    expected = A + B

    assert torch.allclose(
        result, expected, rtol=1e-5, atol=1e-5
    )

    print("Nearest saved input size:", nearest_size)
    print("Selected block size:", block_size)
    print("Normalized score:", score)
    print("Nearest configuration reused successfully!")

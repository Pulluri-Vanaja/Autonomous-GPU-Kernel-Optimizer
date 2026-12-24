
import torch
import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import elementwise_multiply as multiply_module
from experiment_db import get_best_configuration


def test_multiply_reuse_saved_configuration(monkeypatch):
    N = 100000

    gpu_name = torch.cuda.get_device_name(0)

    saved_config = get_best_configuration(
        "elementwise_multiply", N, gpu_name
    )

    assert saved_config is not None, (
        "No saved configuration found!"
    )

    saved_block_size = saved_config[0]

    def fail_if_tuning(*args, **kwargs):
        pytest.fail("Optimizer started tuning instead of reusing saved configuration")

    monkeypatch.setattr(
        multiply_module, "tune_block_size", fail_if_tuning
    )

    A = torch.randn(N, device="cuda")
    B = torch.randn(N, device="cuda")

    result = multiply_module.elementwise_multiply(A, B)
    expected = A * B

    assert torch.allclose(
        result, expected, rtol=1e-5, atol=1e-5
    )

    print("Saved block size:", saved_block_size)
    print("Configuration reused successfully!")

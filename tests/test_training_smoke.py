"""End-to-end smoke tests: the model learns, and the benchmark produces curves.

These stay tiny so they run in seconds in CI, but they exercise the full path:
data -> model -> training -> device sweep -> energy estimate.
"""

import torch

from hwssm.analog.crossbar import DeviceConfig
from hwssm.benchmark.energy import estimate_energy
from hwssm.benchmark.sweep import run_benchmark
from hwssm.data import get_dataloaders
from hwssm.models.ssm import S4DClassifier
from hwssm.training.trainer import train
from hwssm.utils import get_device, set_seed


def test_model_learns_the_task_above_chance():
    set_seed(0)
    tr, te, meta = get_dataloaders("longrange", batch_size=64, length=64,
                                   n_train=1500, n_test=500)
    model = S4DClassifier(d_input=1, d_model=32, d_output=4, n_layers=2, d_state=32)
    hist = train(model, tr, te, get_device(), epochs=6, verbose=False)
    # Four balanced classes => chance is 0.25. A working SSM clears it comfortably.
    assert hist["best_acc"] > 0.6


def test_energy_estimate_favours_analog_and_counts_macs():
    model = S4DClassifier(d_input=1, d_model=16, d_output=4, n_layers=2, d_state=16)
    x = torch.randn(1, 32, 1)
    e = estimate_energy(model, x)
    assert e["macs_per_sample"] > 0
    # Analog compute is modelled as far cheaper per MAC than digital.
    assert e["efficiency_x_compute_only"] > 1.0


def test_benchmark_quick_runs_and_orders_correctly(tmp_path):
    cfg = {
        "seed": 0,
        "data": {"dataset": "longrange", "length": 64, "n_train": 800,
                 "n_test": 400, "batch_size": 64},
        "model": {"d_model": 32, "n_layers": 2, "d_state": 32, "dropout": 0.1},
        "device": {"weight_bits": 4, "write_noise": 0.03, "read_noise": 0.01,
                   "device_variability": 0.02},
        "train": {"epochs": 6},
        "noise_levels": [0.0, 2.0],
        "n_repeats": 2,
    }
    results = run_benchmark(cfg, outdir=str(tmp_path), make_plot=True, verbose=False)

    curves = results["curves"]
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "noise_robustness.png").exists()

    # At the highest noise level, hardware-aware training should be no worse
    # than naive deployment -- the central claim of the project.
    hi = -1
    assert (curves["hardware_aware"]["mean_acc"][hi]
            >= curves["naive"]["mean_acc"][hi] - 0.05)

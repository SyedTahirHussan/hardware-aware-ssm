"""The end-to-end benchmark: train the regimes, sweep device noise, plot, report.

The headline experiment sweeps a single "noise level" multiplier over the
crossbar's stochastic non-idealities and measures classification accuracy for
three models:

    ideal            - digital reference, evaluated with the device model off
    naive (PTQ)      - the ideal-trained weights deployed onto the noisy crossbar
    hardware-aware   - weights trained *through* the crossbar model

At each noise level the deployed models are re-"programmed" several times with
different random device realisations, and we report mean +/- std, because a single
draw of programming noise is not a trustworthy measurement of a stochastic device.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import torch

from ..analog.crossbar import DeviceConfig
from ..training.trainer import evaluate
from .energy import estimate_energy


def noise_sweep(
    model: torch.nn.Module,
    test_loader,
    base_cfg: DeviceConfig,
    noise_levels: List[float],
    device: torch.device,
    n_repeats: int = 3,
    seed: int = 0,
    deploy: bool = True,
) -> Dict[str, List[float]]:
    """Accuracy vs. device-noise multiplier for one trained model.

    Args:
        base_cfg: the reference device configuration; its stochastic magnitudes are
            multiplied by each entry of ``noise_levels``.
        deploy: if True, freeze programming noise (``program``) before each eval,
            modelling one written chip; if False, evaluate with the device model
            off entirely (the digital reference ceiling).
    """
    means, stds = [], []
    for level in noise_levels:
        if not deploy:
            # Reference: device disabled, accuracy is independent of the axis.
            model.set_device_config(DeviceConfig(enabled=False))
            acc = evaluate(model, test_loader, device)["accuracy"]
            means.append(acc)
            stds.append(0.0)
            continue

        cfg = base_cfg.scaled(level)
        model.set_device_config(cfg)
        reps = []
        for r in range(n_repeats):
            # Fresh device realisation per repeat; seeded for reproducibility.
            gen = torch.Generator().manual_seed(seed + r)
            model.program(generator=gen)
            torch.manual_seed(seed + 1000 + r)  # makes read noise reproducible
            reps.append(evaluate(model, test_loader, device)["accuracy"])
        model.deprogram()
        t = torch.tensor(reps)
        means.append(t.mean().item())
        stds.append(t.std(unbiased=False).item())
    return {"noise_levels": noise_levels, "mean_acc": means, "std_acc": stds}


def run_benchmark(
    cfg: dict,
    device: Optional[torch.device] = None,
    outdir: str = "outputs",
    make_plot: bool = True,
    verbose: bool = True,
) -> dict:
    """Train the ideal and hardware-aware models, sweep noise, and write results.

    ``cfg`` is the parsed experiment configuration (see ``configs/*.yaml``).
    Returns the full results dict and also serialises it to ``outdir/results.json``.
    """
    # Imported lazily so importing the package never pulls in the whole stack.
    from ..data import get_dataloaders
    from ..models.ssm import S4DClassifier
    from ..training.trainer import train
    from ..utils import get_device, set_seed

    device = device or get_device()
    seed = cfg.get("seed", 0)
    set_seed(seed)
    os.makedirs(outdir, exist_ok=True)

    d = cfg["data"]
    train_loader, test_loader, meta = get_dataloaders(seed=seed, **d)

    base_device_cfg = DeviceConfig(enabled=True, **cfg.get("device", {}))
    m = cfg["model"]

    def build(device_cfg: DeviceConfig) -> S4DClassifier:
        set_seed(seed)  # identical initialisation for a fair comparison
        return S4DClassifier(
            d_input=meta["d_input"],
            d_output=meta["d_output"],
            device_cfg=device_cfg,
            **m,
        ).to(device)

    tr = cfg.get("train", {})

    if verbose:
        print("=== Training IDEAL model (device off) ===")
    ideal_model = build(DeviceConfig(enabled=False))
    ideal_hist = train(ideal_model, train_loader, test_loader, device, verbose=verbose, **tr)
    ideal_model.load_state_dict(ideal_hist["best_state"])

    if verbose:
        print("\n=== Training HARDWARE-AWARE model (device on during training) ===")
    hwa_model = build(base_device_cfg)
    hwa_hist = train(hwa_model, train_loader, test_loader, device, verbose=verbose, **tr)
    hwa_model.load_state_dict(hwa_hist["best_state"])

    noise_levels = cfg.get("noise_levels", [0.0, 0.5, 1.0, 1.5, 2.0])
    n_repeats = cfg.get("n_repeats", 3)

    if verbose:
        print("\n=== Sweeping device noise ===")
    results = {
        "config": cfg,
        "meta": meta,
        "curves": {
            "ideal": noise_sweep(
                ideal_model, test_loader, base_device_cfg, noise_levels,
                device, n_repeats, seed, deploy=False,
            ),
            "naive": noise_sweep(
                ideal_model, test_loader, base_device_cfg, noise_levels,
                device, n_repeats, seed, deploy=True,
            ),
            "hardware_aware": noise_sweep(
                hwa_model, test_loader, base_device_cfg, noise_levels,
                device, n_repeats, seed, deploy=True,
            ),
        },
        "clean_test_acc": {
            "ideal": ideal_hist["best_acc"],
            "hardware_aware": hwa_hist["best_acc"],
        },
    }

    # Energy estimate on a single example sequence.
    example = next(iter(test_loader))[0][:1].to(device)
    results["energy"] = estimate_energy(hwa_model, example)

    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    if make_plot:
        _plot(results, os.path.join(outdir, "noise_robustness.png"))

    if verbose:
        _print_summary(results)
    return results


def _plot(results: dict, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")  # headless: works in CI and over SSH
    import matplotlib.pyplot as plt

    curves = results["curves"]
    styles = {
        "ideal": ("Ideal (digital reference)", "--", "tab:green"),
        "naive": ("Naive deploy (PTQ to crossbar)", "-o", "tab:red"),
        "hardware_aware": ("Hardware-aware training", "-s", "tab:blue"),
    }
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, (label, fmt, color) in styles.items():
        c = curves[key]
        x = c["noise_levels"]
        mean = torch.tensor(c["mean_acc"])
        std = torch.tensor(c["std_acc"])
        ax.plot(x, mean, fmt, label=label, color=color)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15, color=color)
    ax.set_xlabel("Device noise level (x reference non-idealities)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("SSM robustness on an analog memristor crossbar")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print_summary(results: dict) -> None:
    print("\n================ BENCHMARK SUMMARY ================")
    levels = results["curves"]["naive"]["noise_levels"]
    print(f"{'noise x':>8} | {'ideal':>8} | {'naive':>8} | {'hw-aware':>9}")
    print("-" * 44)
    for i, lv in enumerate(levels):
        print(
            f"{lv:>8.2f} | "
            f"{results['curves']['ideal']['mean_acc'][i]:>8.3f} | "
            f"{results['curves']['naive']['mean_acc'][i]:>8.3f} | "
            f"{results['curves']['hardware_aware']['mean_acc'][i]:>9.3f}"
        )
    e = results["energy"]
    print("-" * 44)
    print(
        f"Crossbar MACs/inference: {e['macs_per_sample']:.0f}  |  "
        f"est. energy efficiency vs digital: "
        f"{e['efficiency_x_with_adc']:.1f}x (with ADC), "
        f"{e['efficiency_x_compute_only']:.1f}x (compute only)"
    )
    print("==================================================\n")

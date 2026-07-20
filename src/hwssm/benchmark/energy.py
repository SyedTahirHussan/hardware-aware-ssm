"""A first-order energy model for the crossbar layers.

This is an order-of-magnitude estimate, not a circuit-level power sign-off. Its
purpose is to make the *why* of in-memory computing quantitative: a digital
accelerator pays to move each weight from memory to an arithmetic unit, whereas a
crossbar performs the multiply-accumulate in place, at the memory cell, and pays
mainly for the analog-to-digital conversion of each column result.

The per-operation constants below are representative figures from the in-memory
computing literature (they vary with technology node and design); every one is
exposed as an argument so a reader can substitute their own numbers. The MAC
counts, by contrast, are exact -- measured from a real forward pass via hooks.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..analog.crossbar import AnalogLinear


def count_macs(model: nn.Module, example_input: torch.Tensor) -> Dict[str, int]:
    """Count multiply-accumulates in every AnalogLinear layer for one input.

    Uses forward hooks so the count reflects how each layer is actually invoked
    (the encoder and channel-mixers run once per timestep; the decoder runs once
    after pooling), rather than a hand-derived formula that could drift from the
    model definition.
    """
    totals: Dict[str, int] = {}
    per_sample = {"macs": 0, "reads": 0}
    handles = []

    def make_hook(name: str, layer: AnalogLinear):
        def hook(_module, inputs, _output):
            x = inputs[0]
            # Every leading dim except the feature dim is an independent MVM.
            n_vectors = int(torch.tensor(x.shape[:-1]).prod().item())
            macs = n_vectors * layer.in_features * layer.out_features
            reads = n_vectors * layer.out_features  # one ADC read per output line
            totals[name] = totals.get(name, 0) + macs
            per_sample["macs"] += macs
            per_sample["reads"] += reads

        return hook

    for name, module in model.named_modules():
        if isinstance(module, AnalogLinear):
            handles.append(module.register_forward_hook(make_hook(name, module)))

    was_training = model.training
    model.eval()
    with torch.no_grad():
        model(example_input)
    model.train(was_training)
    for h in handles:
        h.remove()

    batch = max(1, example_input.shape[0])
    return {
        "per_layer_macs": {k: v // batch for k, v in totals.items()},
        "macs_per_sample": per_sample["macs"] // batch,
        "reads_per_sample": per_sample["reads"] // batch,
    }


def estimate_energy(
    model: nn.Module,
    example_input: torch.Tensor,
    e_mac_digital_pj: float = 1.0,   # ~1 pJ per 8-bit MAC incl. data movement
    e_mac_analog_pj: float = 0.01,   # ~10 fJ in-crossbar analog MAC
    e_adc_pj: float = 0.5,           # ~0.5 pJ amortised per column ADC conversion
) -> Dict[str, float]:
    """Estimate per-inference energy for the crossbar layers, digital vs. analog.

    Returns a dict with the MAC count, both energy estimates (analog split into
    compute-only and compute+ADC), and the resulting efficiency ratio. The ADC
    term is included precisely because it is the honest catch: in real designs the
    converters, not the multiplies, often dominate, and reporting the compute-only
    number alone would overstate the win.
    """
    counts = count_macs(model, example_input)
    macs = counts["macs_per_sample"]
    reads = counts["reads_per_sample"]

    digital_pj = macs * e_mac_digital_pj
    analog_compute_pj = macs * e_mac_analog_pj
    analog_total_pj = analog_compute_pj + reads * e_adc_pj

    return {
        "macs_per_sample": float(macs),
        "adc_reads_per_sample": float(reads),
        "digital_energy_pj": digital_pj,
        "analog_compute_energy_pj": analog_compute_pj,
        "analog_total_energy_pj": analog_total_pj,
        "efficiency_x_compute_only": digital_pj / max(analog_compute_pj, 1e-12),
        "efficiency_x_with_adc": digital_pj / max(analog_total_pj, 1e-12),
    }

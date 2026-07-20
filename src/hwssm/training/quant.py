"""Fake quantization with a straight-through estimator (STE).

An analog memristor cell stores a weight as one of a finite number of programmable
conductance states -- typically the equivalent of 3-6 bits. Rounding a trained
floating-point weight to that grid is non-differentiable (its gradient is zero
almost everywhere), so we cannot train through it directly.

The standard fix, used throughout quantization-aware training, is the
straight-through estimator: quantize on the forward pass but pretend the operation
was the identity on the backward pass. The model then experiences the quantized
weights while still receiving a useful gradient, and learns parameters that are
robust to the rounding it will suffer on real hardware.
"""

from __future__ import annotations

import torch


def quantize_scale(weight: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Per-tensor symmetric scale: the step size of the conductance grid.

    We use signed symmetric quantization, which mirrors how a signed weight is
    realised on hardware as a differential conductance pair (G+ - G-): the number
    of *distinguishable levels* is what limits precision, and that is exactly what
    ``n_bits`` controls here.
    """
    if n_bits < 1:
        raise ValueError(f"n_bits must be >= 1, got {n_bits}")
    q_max = 2 ** (n_bits - 1) - 1  # e.g. 4 bits -> levels in [-7, 7]
    max_abs = weight.detach().abs().max()
    # Guard the degenerate all-zeros case so we never divide by zero.
    scale = max_abs / q_max if max_abs > 0 else torch.ones((), device=weight.device)
    return scale.clamp_min(torch.finfo(weight.dtype).tiny)


class _FakeQuantSTE(torch.autograd.Function):
    """round-to-grid on forward, identity on backward (the STE trick)."""

    @staticmethod
    def forward(ctx, weight: torch.Tensor, scale: torch.Tensor, q_max: int) -> torch.Tensor:
        q = torch.clamp(torch.round(weight / scale), -q_max, q_max)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Pass the gradient straight through to the weight; scale/q_max need none.
        return grad_output, None, None


def fake_quantize(weight: torch.Tensor, n_bits: int) -> torch.Tensor:
    """Quantize ``weight`` to a signed ``n_bits`` grid, differentiably via STE.

    Returns a tensor equal to the quantized weights in value but whose gradient
    flows to ``weight`` unchanged. With ``n_bits`` large this is a near-identity,
    which is why the same code path serves both the high-precision baseline and the
    aggressively-quantized hardware model.
    """
    scale = quantize_scale(weight, n_bits)
    q_max = 2 ** (n_bits - 1) - 1
    return _FakeQuantSTE.apply(weight, scale, q_max)

"""A differentiable model of an analog memristor-crossbar matrix-vector multiply.

A crossbar computes ``y = W x`` in the analog domain in a single step: inputs are
applied as voltages on the rows, weights are stored as conductances at the cross
points, and Ohm's + Kirchhoff's laws sum the currents down each column. This O(1)
matrix-vector product is why in-memory computing is attractive for the linear
recurrences inside state-space models -- but the analog nature also injects error
that a floating-point model never sees.

``AnalogLinear`` is a drop-in replacement for ``nn.Linear`` that simulates the
dominant, well-documented non-idealities of a resistive crossbar:

  1. Finite conductance levels   - weights are quantized to an n-bit grid (STE).
  2. Programming / write noise    - the value actually written to a cell deviates
                                    from its target; frozen at "program" time.
  3. Device-to-device variability - each cell has a fixed multiplicative gain error.
  4. Read noise                   - fresh thermal/shot noise on every inference.
  5. Conductance drift            - a slow multiplicative decay of stored state.

The design goal is that the *same* module supports three regimes selected by the
caller: an ideal FP32 baseline (all effects off), naive post-training deployment
(effects on only at eval), and hardware-aware training (effects on during the
training forward pass so the optimizer can compensate).
"""

from __future__ import annotations

import dataclasses
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..training.quant import fake_quantize


@dataclasses.dataclass
class DeviceConfig:
    """Physical non-idealities of the simulated crossbar.

    All noise magnitudes are expressed as a fraction of the weight tensor's own
    dynamic range, which keeps them scale-free and directly comparable to numbers
    reported in the RRAM / PCM literature (typically a few percent).
    """

    enabled: bool = False            # master switch; False => exact FP32 matmul
    weight_bits: int = 4             # programmable conductance levels = 2**bits
    write_noise: float = 0.03        # std of programming error (frac. of range)
    read_noise: float = 0.01         # std of per-inference read noise (frac.)
    device_variability: float = 0.02 # std of fixed per-cell gain error (frac.)
    drift: float = 0.0               # multiplicative conductance decay, 0 = none

    def scaled(self, factor: float) -> "DeviceConfig":
        """Return a copy with all *stochastic* magnitudes scaled by ``factor``.

        Used by the benchmark to sweep a single "noise level" knob while holding
        bit-precision fixed.
        """
        return dataclasses.replace(
            self,
            write_noise=self.write_noise * factor,
            read_noise=self.read_noise * factor,
            device_variability=self.device_variability * factor,
        )


class AnalogLinear(nn.Module):
    """Linear layer whose forward pass optionally runs through the crossbar model.

    Args:
        in_features, out_features, bias: as in ``nn.Linear``.
        device_cfg: the non-ideality configuration. If ``None`` or
            ``device_cfg.enabled is False`` the layer is an exact linear map.

    Deployment vs. training semantics:
        * During ``train()`` with an enabled config, every forward pass re-samples
          write noise. Averaged over a training run this teaches the weights to be
          robust to *any* programming outcome, not one particular one.
        * ``program(generator)`` freezes one realisation of write noise and per-cell
          variability into buffers, modelling a chip that has been written once.
          Subsequent ``eval()`` forwards reuse that frozen state and add only fresh
          read noise -- the faithful picture of inference on deployed hardware.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        device_cfg: Optional[DeviceConfig] = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.device_cfg = device_cfg or DeviceConfig()

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self.reset_parameters()

        # Frozen programmed state (populated by .program()); None until deployed.
        self.register_buffer("_prog_weight", None, persistent=False)

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    # -- the device transform -------------------------------------------------
    def _weight_range(self, weight: torch.Tensor) -> torch.Tensor:
        return weight.detach().abs().max().clamp_min(torch.finfo(weight.dtype).tiny)

    def _apply_device(
        self,
        weight: torch.Tensor,
        generator: Optional[torch.Generator],
        sample_write: bool,
    ) -> torch.Tensor:
        """Map ideal ``weight`` to the conductance actually seen by the array."""
        cfg = self.device_cfg
        rng = self._weight_range(weight)

        # 1) Finite programmable levels (differentiable via STE).
        w = fake_quantize(weight, cfg.weight_bits)

        # 2) Programming / write error -- a fixed additive perturbation per cell.
        if sample_write and cfg.write_noise > 0:
            w = w + torch.randn(w.shape, generator=generator, device=w.device) * (
                cfg.write_noise * rng
            )

        # 3) Device-to-device variability -- a fixed multiplicative gain per cell.
        if sample_write and cfg.device_variability > 0:
            gain = 1.0 + torch.randn(
                w.shape, generator=generator, device=w.device
            ) * cfg.device_variability
            w = w * gain

        # 4) Conductance drift -- a slow uniform decay of stored magnitude.
        if cfg.drift > 0:
            w = w * (1.0 - cfg.drift)

        return w

    def _read_noise(
        self, weight: torch.Tensor, generator: Optional[torch.Generator]
    ) -> torch.Tensor:
        cfg = self.device_cfg
        if cfg.read_noise <= 0:
            return weight
        rng = self._weight_range(weight)
        noise = torch.randn(weight.shape, generator=generator, device=weight.device)
        return weight + noise * (cfg.read_noise * rng)

    # -- deployment -----------------------------------------------------------
    @torch.no_grad()
    def program(self, generator: Optional[torch.Generator] = None) -> None:
        """Freeze one realisation of write noise + variability into the array.

        Call once after training to model writing the trained weights onto a
        physical chip. ``eval()`` forwards then reuse this frozen conductance map.
        """
        self._prog_weight = self._apply_device(
            self.weight, generator=generator, sample_write=True
        )

    @torch.no_grad()
    def deprogram(self) -> None:
        self._prog_weight = None

    # -- forward --------------------------------------------------------------
    def forward(
        self, x: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        cfg = self.device_cfg
        if not cfg.enabled:
            return F.linear(x, self.weight, self.bias)

        if self.training:
            # Re-sample write noise every step so training sees the full noise
            # distribution rather than overfitting to one frozen chip.
            w = self._apply_device(self.weight, generator=generator, sample_write=True)
            w = self._read_noise(w, generator=generator)
        elif self._prog_weight is not None:
            # Deployed: reuse frozen conductances, add only fresh read noise.
            w = self._read_noise(self._prog_weight, generator=generator)
        else:
            # Enabled but not programmed: quantize + one on-the-fly noise draw.
            # This is the "naive PTQ" evaluation path.
            w = self._apply_device(self.weight, generator=generator, sample_write=True)
            w = self._read_noise(w, generator=generator)

        return F.linear(x, w, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, device_enabled={self.device_cfg.enabled}, "
            f"weight_bits={self.device_cfg.weight_bits}"
        )

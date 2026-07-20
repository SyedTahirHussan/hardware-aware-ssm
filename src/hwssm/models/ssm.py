"""A diagonal state-space model (S4D) sequence classifier.

Why this model, for this project:
    The Adaptive In-Memory Computing group implements sequence models of the
    S4 / structured-state-space family in hardware. The reason they are a natural
    target for in-memory computing is structural: an SSM layer is a *linear*
    recurrence, ``x_k = A x_{k-1} + B u_k``, whose per-step work is a matrix-vector
    product -- exactly the operation a memristor crossbar performs in one analog
    step. This file implements the diagonal variant (S4D, Gu et al. 2022), which
    keeps the recurrence a set of independent scalar modes and therefore admits an
    efficient convolutional form.

Where the analog hardware lives:
    The SSM convolution itself is computed in floating point here (it is a small
    depthwise operation); the large, MAC-dominant weight matrices -- the input
    encoder, the per-block channel-mixing projection, and the output decoder -- are
    ``AnalogLinear`` layers, i.e. the operations we map onto the crossbar. This
    mirrors real accelerators, where the dense projections dominate both the
    parameter count and the energy budget.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..analog.crossbar import AnalogLinear, DeviceConfig


def causal_conv_fft(u: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Depthwise causal convolution of a sequence with a per-channel kernel, via FFT.

    Args:
        u: inputs, shape ``(batch, length, channels)``.
        k: convolution kernels, shape ``(channels, length)``.

    Returns:
        ``(batch, length, channels)``. Linear (non-circular) convolution truncated
        to the input length -- the causal SSM response.
    """
    length = u.shape[1]
    n = 2 * length  # zero-pad to avoid circular wrap-around
    k_f = torch.fft.rfft(k, n=n)                       # (channels, n//2+1)
    u_f = torch.fft.rfft(u.transpose(1, 2), n=n)       # (batch, channels, n//2+1)
    y = torch.fft.irfft(u_f * k_f.unsqueeze(0), n=n)   # (batch, channels, n)
    return y[..., :length].transpose(1, 2)             # (batch, length, channels)


class S4DKernel(nn.Module):
    """Learns the diagonal SSM parameters and materialises its convolution kernel.

    The state matrix ``A`` is diagonal and complex, stored through a stable
    parameterisation: its real part is ``-exp(log_A_real)`` so poles always stay
    inside the unit circle after discretisation, guaranteeing a stable recurrence.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dt_min: float = 1e-3,
        dt_max: float = 1e-1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # Per-channel timestep, log-spaced in [dt_min, dt_max] (S4D init).
        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(
            dt_min
        )
        self.log_dt = nn.Parameter(log_dt)

        # Diagonal A = -exp(log_A_real) + i * A_imag.  S4D-Lin imaginary init.
        self.log_A_real = nn.Parameter(
            torch.log(0.5 * torch.ones(d_model, d_state))
        )
        self.A_imag = nn.Parameter(
            math.pi * torch.arange(d_state).float().repeat(d_model, 1)
        )

        # Output/readout coefficients C (complex), stored as two real params.
        c = torch.randn(d_model, d_state, 2) / math.sqrt(d_state)
        self.C_real = nn.Parameter(c[..., 0].contiguous())
        self.C_imag = nn.Parameter(c[..., 1].contiguous())

    def forward(self, length: int) -> torch.Tensor:
        """Return the real convolution kernel, shape ``(d_model, length)``."""
        dt = torch.exp(self.log_dt).unsqueeze(-1)                 # (H, 1)
        A = -torch.exp(self.log_A_real) + 1j * self.A_imag        # (H, N)
        C = torch.complex(self.C_real, self.C_imag)               # (H, N)

        dtA = dt * A                                              # (H, N)
        dA = torch.exp(dtA)                                       # discrete pole
        # Zero-order-hold input matrix with B = 1 (folded into C), guarding A~=0.
        dB = torch.where(
            A.abs() > 1e-7, (dA - 1.0) / A, dt.to(A.dtype)
        )
        C = C * dB                                                # (H, N)

        # Vandermonde: dA_n^l for l = 0 .. length-1.
        l = torch.arange(length, device=dA.device)
        vander = dA.unsqueeze(-1) ** l                            # (H, N, length)
        # 2 * Re(sum_n C_n * dA_n^l): factor 2 recovers the conjugate half-modes.
        k = 2.0 * torch.einsum("hn,hnl->hl", C, vander).real
        return k


class S4DBlock(nn.Module):
    """One residual S4D block: SSM convolution -> activation -> crossbar mixing."""

    def __init__(
        self,
        d_model: int,
        d_state: int,
        device_cfg: Optional[DeviceConfig] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.kernel = S4DKernel(d_model, d_state)
        # Direct feed-through term D (the "skip" inside the SSM).
        self.D = nn.Parameter(torch.randn(d_model))
        # Position-wise channel mixing -- mapped onto the analog crossbar.
        self.mix = AnalogLinear(d_model, d_model, device_cfg=device_cfg)
        self.dropout = nn.Dropout(dropout)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        z = self.norm(u)
        k = self.kernel(z.shape[1])           # (H, L)
        y = causal_conv_fft(z, k)             # (B, L, H)
        y = y + z * self.D                    # feed-through
        y = F.gelu(y)
        y = self.mix(y)                       # <-- analog matrix-vector products
        y = self.dropout(y)
        return u + y                          # residual connection


class S4DClassifier(nn.Module):
    """Encoder -> stacked S4D blocks -> mean-pool -> decoder.

    The encoder and decoder are ``AnalogLinear`` layers, so *every* dense
    projection in the network -- input lift, channel mixing, and readout -- runs
    through the crossbar model. Toggling the device config therefore switches the
    entire network between an ideal digital model and its analog realisation.
    """

    def __init__(
        self,
        d_input: int = 1,
        d_model: int = 64,
        d_output: int = 10,
        n_layers: int = 2,
        d_state: int = 64,
        device_cfg: Optional[DeviceConfig] = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.device_cfg = device_cfg or DeviceConfig()
        self.encoder = AnalogLinear(d_input, d_model, device_cfg=self.device_cfg)
        self.blocks = nn.ModuleList(
            [
                S4DBlock(d_model, d_state, device_cfg=self.device_cfg, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)
        self.decoder = AnalogLinear(d_model, d_output, device_cfg=self.device_cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ``(batch, length, d_input)`` -> logits ``(batch, d_output)``."""
        x = self.encoder(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = x.mean(dim=1)          # global average pool over the sequence
        return self.decoder(x)

    # -- device orchestration -------------------------------------------------
    def analog_layers(self):
        for module in self.modules():
            if isinstance(module, AnalogLinear):
                yield module

    def set_device_config(self, cfg: DeviceConfig) -> None:
        """Point every crossbar layer at a new device configuration in place."""
        self.device_cfg = cfg
        for layer in self.analog_layers():
            layer.device_cfg = cfg

    def program(self, generator: Optional[torch.Generator] = None) -> None:
        """Freeze programmed conductances in every crossbar layer (deployment)."""
        for layer in self.analog_layers():
            layer.program(generator=generator)

    def deprogram(self) -> None:
        for layer in self.analog_layers():
            layer.deprogram()

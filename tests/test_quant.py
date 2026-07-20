"""Fake quantization: level count, STE gradient behaviour, high-bit identity."""

import torch

from hwssm.training.quant import fake_quantize, quantize_scale


def test_quantize_limits_distinct_levels():
    w = torch.linspace(-1, 1, 1000)
    q = fake_quantize(w, n_bits=3)  # signed 3-bit -> at most 2*7+1 = 15 levels
    assert q.unique().numel() <= 15


def test_straight_through_gradient_is_identity():
    w = torch.randn(64, requires_grad=True)
    q = fake_quantize(w, n_bits=4)
    q.sum().backward()
    # STE => d(sum q)/dw = 1 for every element, despite the rounding.
    assert torch.allclose(w.grad, torch.ones_like(w))


def test_high_bits_approaches_identity():
    w = torch.randn(256)
    q = fake_quantize(w, n_bits=12)
    assert torch.allclose(q, w, atol=1e-2)


def test_quantized_values_are_bounded_by_input_range():
    w = torch.randn(500) * 5.0
    q = fake_quantize(w, n_bits=4)
    assert q.abs().max() <= w.abs().max() + 1e-6


def test_scale_handles_all_zeros():
    w = torch.zeros(10)
    scale = quantize_scale(w, n_bits=4)
    assert torch.isfinite(scale) and scale > 0
    assert torch.allclose(fake_quantize(w, 4), w)

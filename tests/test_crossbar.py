"""AnalogLinear device model: disabled==exact, non-idealities, deployment, grads."""

import torch

from hwssm.analog.crossbar import AnalogLinear, DeviceConfig


def test_disabled_matches_exact_linear():
    layer = AnalogLinear(8, 4, device_cfg=DeviceConfig(enabled=False))
    x = torch.randn(5, 8)
    expected = torch.nn.functional.linear(x, layer.weight, layer.bias)
    assert torch.allclose(layer(x), expected)


def test_enabled_perturbs_output():
    torch.manual_seed(0)
    cfg = DeviceConfig(enabled=True, weight_bits=3, write_noise=0.1, read_noise=0.02)
    layer = AnalogLinear(16, 8, device_cfg=cfg)
    x = torch.randn(4, 16)
    layer.eval()  # naive-PTQ path: quantize + noise
    exact = torch.nn.functional.linear(x, layer.weight, layer.bias)
    assert not torch.allclose(layer(x), exact, atol=1e-4)


def test_more_write_noise_means_more_deviation():
    torch.manual_seed(0)
    x = torch.randn(32, 16)
    ref = None
    deviations = []
    for wn in (0.0, 0.05, 0.2):
        cfg = DeviceConfig(enabled=True, weight_bits=6, write_noise=wn,
                           read_noise=0.0, device_variability=0.0)
        layer = AnalogLinear(16, 8, bias=False, device_cfg=cfg)
        torch.manual_seed(123)  # same weights each iteration
        layer.reset_parameters()
        exact = torch.nn.functional.linear(x, layer.weight)
        layer.eval()
        torch.manual_seed(7)
        out = layer(x)
        deviations.append((out - exact).abs().mean().item())
    # Deviation should grow monotonically with programming noise.
    assert deviations[0] <= deviations[1] <= deviations[2]


def test_program_freezes_state_but_read_noise_still_varies():
    cfg = DeviceConfig(enabled=True, weight_bits=4, write_noise=0.1, read_noise=0.05)
    layer = AnalogLinear(16, 8, device_cfg=cfg).eval()
    gen = torch.Generator().manual_seed(0)
    layer.program(generator=gen)
    frozen = layer._prog_weight.clone()
    x = torch.randn(4, 16)
    # Two reads differ (read noise) ...
    torch.manual_seed(1); a = layer(x)
    torch.manual_seed(2); b = layer(x)
    assert not torch.allclose(a, b)
    # ... but the programmed conductance map itself is unchanged.
    assert torch.allclose(layer._prog_weight, frozen)


def test_gradient_flows_through_device_model():
    cfg = DeviceConfig(enabled=True, weight_bits=4, write_noise=0.05)
    layer = AnalogLinear(16, 8, device_cfg=cfg)
    layer.train()
    x = torch.randn(4, 16)
    layer(x).sum().backward()
    assert layer.weight.grad is not None
    assert torch.isfinite(layer.weight.grad).all()


def test_scaled_config_only_touches_stochastic_terms():
    base = DeviceConfig(enabled=True, weight_bits=4, write_noise=0.03,
                        read_noise=0.01, device_variability=0.02)
    s = base.scaled(2.0)
    assert s.write_noise == 0.06 and s.read_noise == 0.02 and s.device_variability == 0.04
    assert s.weight_bits == 4  # precision is a design choice, not a noise level

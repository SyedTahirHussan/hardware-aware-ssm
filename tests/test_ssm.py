"""SSM correctness: causal conv, kernel stability, model forward and gradients."""

import torch

from hwssm.analog.crossbar import DeviceConfig
from hwssm.models.ssm import S4DClassifier, S4DKernel, causal_conv_fft


def test_causal_conv_matches_direct_convolution():
    torch.manual_seed(0)
    b, length, h = 2, 12, 3
    u = torch.randn(b, length, h)
    k = torch.randn(h, length)
    y = causal_conv_fft(u, k)

    # Reference: explicit causal convolution y[t] = sum_{s<=t} u[s] k[t-s].
    ref = torch.zeros_like(y)
    for t in range(length):
        for s in range(t + 1):
            ref[:, t, :] += u[:, s, :] * k[:, t - s]
    assert torch.allclose(y, ref, atol=1e-4)


def test_kernel_shape_and_stability():
    kernel = S4DKernel(d_model=8, d_state=16)
    k = kernel(length=64)
    assert k.shape == (8, 64)
    assert torch.isfinite(k).all()
    # A stable SSM has a decaying impulse response: late taps are not larger
    # in magnitude than early ones, on average.
    early = k[:, :8].abs().mean()
    late = k[:, -8:].abs().mean()
    assert late <= early + 1e-4


def test_classifier_forward_shape():
    model = S4DClassifier(d_input=1, d_model=16, d_output=4, n_layers=2, d_state=16)
    x = torch.randn(5, 32, 1)
    logits = model(x)
    assert logits.shape == (5, 4)


def test_backprop_reaches_all_parameters():
    model = S4DClassifier(d_input=1, d_model=16, d_output=4, n_layers=2, d_state=16)
    x = torch.randn(3, 24, 1)
    model(x).sum().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient reached {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient in {name}"


def test_device_config_propagates_to_all_analog_layers():
    model = S4DClassifier(d_input=1, d_model=16, d_output=4, n_layers=2, d_state=16)
    new = DeviceConfig(enabled=True, weight_bits=3)
    model.set_device_config(new)
    layers = list(model.analog_layers())
    assert len(layers) >= 3  # encoder + one mix per block + decoder
    assert all(l.device_cfg is new for l in layers)

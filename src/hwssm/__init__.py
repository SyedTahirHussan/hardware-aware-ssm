"""hwssm - Hardware-aware state-space sequence models on analog in-memory hardware.

This package demonstrates the algorithm/hardware co-design loop at the heart of
in-memory neuromorphic computing:

    models/     a diagonal state-space model (S4D-style) sequence classifier
    analog/     a differentiable memristor-crossbar model with device non-idealities
    training/   fake-quantization + noise-aware ("hardware-aware") training
    benchmark/  accuracy-vs-noise sweeps and an analog energy estimate

The scientific claim the code substantiates: naively deploying a floating-point
SSM onto noisy, quantized analog hardware collapses its accuracy, but injecting
the device model into the training forward pass (hardware-aware training) largely
recovers it -- the core value proposition of device/algorithm co-design.
"""

__version__ = "0.1.0"

# Hardware-Aware State-Space Models on Analog In-Memory Hardware

[![CI](https://github.com/SyedTahirHussan/hardware-aware-ssm/actions/workflows/ci.yml/badge.svg)](https://github.com/SyedTahirHussan/hardware-aware-ssm/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A reproducible study of the algorithm/hardware co-design loop for neuromorphic in-memory computing.**

This project trains a structured state-space sequence model (S4D) and asks a
question the neuromorphic-computing field cares about deeply: *what happens to a
neural network when you deploy it onto a real analog memristor crossbar, with all
its device non-idealities — and can smarter training fix it?*

The answer, reproduced end-to-end by the code here on CPU in ~90 seconds:

| Device noise (× reference) | Ideal (digital) | Naive deploy (PTQ) | **Hardware-aware training** |
|:--------------------------:|:---------------:|:------------------:|:---------------------------:|
| 0.0× | 1.000 | 0.998 | **1.000** |
| 1.0× | 1.000 | 0.916 | **1.000** |
| 2.0× | 1.000 | 0.565 | **0.974** |
| 3.0× | 1.000 | 0.446 | **0.817** |

<p align="center">
  <img src="docs/figures/noise_robustness.png" width="620" alt="Accuracy vs. device noise for the three regimes">
</p>

Naively deploying a floating-point model onto the noisy, quantized crossbar
collapses its accuracy toward the 25% chance floor. **Training the model *through* a
differentiable device model recovers almost all of it** — the core value
proposition of device/algorithm co-design, demonstrated on a self-contained
benchmark. A first-order energy model estimates the crossbar's matrix-vector
products at **~46× better energy efficiency** than a digital baseline (including
ADC overhead).

---

## Why this project

This repository was written as a technical demonstrator for the **MINDnet PhD
position on hybrid electronic/photonic neuromorphic computing at PGI-14,
Forschungszentrum Jülich** (Adaptive In-Memory Computing group). It targets three
of the project's stated tasks directly:

- **"Develop hardware-aware machine learning models incorporating device
  constraints"** → the [`AnalogLinear`](src/hwssm/analog/crossbar.py) crossbar model
  and quantization-aware [`S4DClassifier`](src/hwssm/models/ssm.py).
- **"Design and implement hardware-efficient training methodologies"** → the
  noise-aware / straight-through-estimator [training path](src/hwssm/training/).
- **"Conduct comparative benchmarking and performance analysis against
  state-of-the-art"** → the [benchmark harness](src/hwssm/benchmark/) that produces
  the table and figure above.

The S4/SSM model family is chosen deliberately: it is exactly what the AIM group
implements in hardware, and it is a *natural* fit for in-memory computing because
an SSM layer is a linear recurrence whose per-step cost is a matrix-vector
product — the one operation a memristor crossbar performs in a single analog step.

## What it models

The [`AnalogLinear`](src/hwssm/analog/crossbar.py) layer is a drop-in replacement
for `nn.Linear` that simulates the dominant, well-documented non-idealities of a
resistive (memristor / RRAM / PCM) crossbar:

| Effect | What it captures |
|---|---|
| **Finite conductance levels** | Weights are quantized to an *n*-bit grid (4-bit by default), differentiably via a straight-through estimator. |
| **Programming / write noise** | The conductance actually written to a cell deviates from its target; frozen at "program" time. |
| **Device-to-device variability** | Each cell has a fixed multiplicative gain error. |
| **Read noise** | Fresh thermal/shot noise on every inference. |
| **Conductance drift** | A slow multiplicative decay of the stored state. |

The same module drives all three experimental regimes by toggling *when* the
device model is active: off (ideal), on-at-eval-only (naive PTQ), or on-during-
training (hardware-aware).

## Quickstart

```bash
# 1. Environment (CPU-only; no GPU required)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Reproduce the headline result (~90s on a laptop CPU)
hwssm benchmark -c configs/longrange.yaml --outdir outputs
#   -> outputs/results.json  and  outputs/noise_robustness.png

# 3. Run the test suite
pytest

# 4. (optional) The canonical sequential-MNIST benchmark
pip install torchvision
hwssm benchmark -c configs/smnist.yaml
```

A 30-second smoke run: `hwssm benchmark -c configs/longrange.yaml --quick`.

## The benchmark task

The default dataset is a **self-contained synthetic long-range memory task** (no
downloads, fully deterministic, so CI always reproduces it). Each input is a long
noisy sequence with two "cue" impulses hidden in its first quarter; the label
depends on the *joint* sign of both cues. Because that joint information cannot be
recovered from the sequence mean, a memoryless model is provably stuck at 25% —
the task genuinely requires the SSM to carry information across the whole sequence.
Sequential MNIST (the canonical SSM benchmark) is also included via
`configs/smnist.yaml`.

## Project layout

```
src/hwssm/
├── analog/crossbar.py     # AnalogLinear: the differentiable device model
├── models/ssm.py          # S4D diagonal state-space classifier
├── training/
│   ├── quant.py           # fake quantization with a straight-through estimator
│   └── trainer.py         # training / evaluation loops for the three regimes
├── benchmark/
│   ├── sweep.py           # accuracy-vs-noise sweep + plotting
│   └── energy.py          # first-order analog-vs-digital energy model
├── data.py                # synthetic long-range task + sequential MNIST
├── utils.py               # seeding / reproducibility helpers
└── cli.py                 # `hwssm train` / `hwssm benchmark`
tests/                     # 24 unit + smoke tests (run in seconds)
configs/                   # declarative YAML experiments
docs/design.md             # the design document / spec
```

## Reproducibility

Every experiment threads one integer seed through Python, NumPy, and Torch;
deterministic Torch algorithms are enabled; and the stochastic device effects draw
from explicitly-seeded generators. The GitHub Actions workflow reruns the full test
suite and a quick benchmark on every push, so the central claim is verified on a
clean machine, not just locally.

## Honest scope

This is a **device-model and training-methodology study, not a SPICE-level circuit
simulation.** The non-idealities are behavioural abstractions calibrated to the
magnitudes reported in the RRAM/PCM literature, and the energy figures are a
transparent order-of-magnitude estimate with every constant exposed as an argument
(see [`energy.py`](src/hwssm/benchmark/energy.py)). Grounding these abstractions in
measured device data — and extending the model toward the optical domain — is
exactly the kind of work I would pursue inside PGI-14.

## Author

**Syed Tahir Hussan** — applied machine-learning & software engineer.
MS Software Engineering (CGPA 3.85/4.0).
[LinkedIn](https://linkedin.com/in/syedtahirhussan) ·
[GitHub](https://github.com/SyedTahirHussan)

## License

MIT — see [LICENSE](LICENSE).

## References

- A. Gu, K. Goel, C. Ré. *Efficiently Modeling Long Sequences with Structured State Spaces (S4).* ICLR 2022.
- A. Gu et al. *On the Parameterization and Initialization of Diagonal State Space Models (S4D).* NeurIPS 2022.
- Y. Bengio, N. Léonard, A. Courville. *Estimating or Propagating Gradients Through Stochastic Neurons (straight-through estimator).* 2013.
- V. Joshi et al. *Accurate deep neural network inference using computational phase-change memory.* Nature Communications, 2020.

# Design: Hardware-Aware SSMs on Analog In-Memory Hardware

*Design document / specification. Written before implementation; kept in sync with
the code.*

## 1. Problem and goal

In-memory computing accelerators execute a neural network's matrix-vector products
directly inside a memristor crossbar, trading digital exactness for large gains in
energy efficiency. The trade is analog non-idealities: finite conductance
precision, programming and read noise, cell-to-cell variability, and drift. A model
trained in floating point and dropped onto such hardware can lose most of its
accuracy.

**Goal:** build a small, reproducible, CPU-only artifact that (a) models these
non-idealities in a differentiable way, (b) implements *hardware-aware training*
that trains through them, and (c) quantifies the accuracy and energy consequences
against clear baselines — on a sequence model (S4/SSM) representative of the target
research group's hardware work.

## 2. Non-goals

- Not a SPICE / circuit-level simulation. Non-idealities are behavioural
  abstractions at the weight-tensor level.
- Not a GPU-scale training study. Everything must run on a laptop CPU in minutes.
- Not a claim of novel device physics. The contribution is the ML methodology and
  the clean, reproducible comparison.

## 3. Architecture

Four decoupled units, each independently testable:

```
data.py ──► models/ssm.py ──► training/ ──► benchmark/
             (uses analog/)     (uses analog/quant)   (uses all)
```

### 3.1 `analog/crossbar.py` — device model
`AnalogLinear(nn.Module)`: an `nn.Linear` replacement whose forward pass optionally
routes the weight through a device transform (quantize → write noise → variability →
drift) before the matmul, plus per-inference read noise. A `DeviceConfig` dataclass
holds all magnitudes as fractions of the weight range. `program()` freezes one
realisation of write noise for deployment-style evaluation; `train()` re-samples it
each step for noise-aware training.

**Interface:** constructor mirrors `nn.Linear` plus `device_cfg`; extra methods
`program(generator)`, `deprogram()`. Depends only on `training/quant.py`.

### 3.2 `models/ssm.py` — the model
Diagonal state-space model (S4D). `S4DKernel` learns complex diagonal `A`, timestep
`dt`, and readout `C`, and materialises a convolution kernel; `causal_conv_fft`
applies it in O(L log L). `S4DBlock` = norm → SSM conv → feed-through → GELU →
`AnalogLinear` channel mixing → residual. `S4DClassifier` = analog encoder → blocks
→ mean-pool → analog decoder. All dense projections are `AnalogLinear`, so toggling
the device config switches the whole network between digital and analog.

### 3.3 `training/` — quantization and loops
`quant.py`: `fake_quantize` with a straight-through estimator (round on forward,
identity on backward). `trainer.py`: AdamW + cosine schedule, `train()` and
`evaluate()`; no per-experiment tuning, to keep the comparison fair.

### 3.4 `benchmark/` — the experiment
`sweep.py`: trains the ideal and hardware-aware models, sweeps a noise multiplier,
programs deployed models several times per level for mean±std, plots, and writes
`results.json`. `energy.py`: hook-based exact MAC counting + a first-order
digital-vs-analog energy estimate with exposed per-op constants.

## 4. Experimental design

Three regimes, two trained models (the ideal model is reused for the naive curve):

| Regime | Train device | Eval device |
|---|---|---|
| ideal | off | off (reference ceiling) |
| naive (PTQ) | off | on |
| hardware-aware | on | on |

**Metric:** test accuracy vs. a scalar noise multiplier applied to the reference
`DeviceConfig`. Deployed models are re-programmed `n_repeats` times per level;
report mean ± std. **Success criterion:** hardware-aware ≥ naive at every noise
level, with a widening gap as noise grows.

## 5. Data

Default `longrange`: two-cue synthetic memory task, deterministic, no download,
provably requires sequential memory (label depends on joint cue state, invisible to
the sequence mean). Optional `smnist` for legibility to the SSM literature.

## 6. Reproducibility & CI

Single seed threaded through all RNGs; deterministic Torch ops; seeded device
generators. GitHub Actions runs `pytest` + a `--quick` benchmark on every push.

## 7. Results (reference run, `configs/longrange.yaml`)

Naive deploy degrades 0.998 → 0.446 across 0–3× noise; hardware-aware holds 1.000 →
0.817. Estimated crossbar energy efficiency ≈ 46× (with ADC) vs. digital. See
`docs/figures/`.

## 8. Extensions (future work)

Calibrate non-idealities to measured RRAM/PCM data; add IR-drop and stuck-at
faults; extend the device model toward the photonic domain (finite extinction
ratio, shot noise, limited phase precision) to match the hybrid electronic/photonic
theme; hardware-in-the-loop training.

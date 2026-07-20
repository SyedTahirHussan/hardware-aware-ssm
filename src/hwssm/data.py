"""Datasets for the benchmark.

Two options, chosen deliberately:

  * ``longrange`` (default) - a fully self-contained, deterministic synthetic task
    that *requires* long-range memory, so it needs no downloads and always runs in
    CI. A model must detect two "cue" impulses hidden early in a long noisy
    sequence and remember *both* until a mean-pooled readout at the end. Because
    the label depends on the joint state of the two cues, a memoryless or
    pool-then-linear model is provably stuck near chance (25%): the sequence model
    has to carry information across the whole sequence.

  * ``smnist`` - sequential MNIST: each 28x28 image is flattened into a length-784
    scalar sequence and classified one pixel at a time. This is the canonical
    benchmark for the S4/SSM family, included so results are legible to readers who
    know that literature. Requires ``torchvision`` and a one-time download.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import DataLoader, TensorDataset


# --------------------------------------------------------------------------- #
# Synthetic long-range task
# --------------------------------------------------------------------------- #
def make_longrange(
    n_samples: int,
    length: int = 128,
    noise: float = 0.1,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate the two-cue long-range memory task.

    Each sequence is background Gaussian noise with two impulse "cues" placed in
    its first quarter. Each cue carries a sign bit; the four classes enumerate the
    joint ``(bit1, bit2)`` state. Distinguishing ``(+,-)`` from ``(-,+)`` is
    impossible from the sequence mean alone, so the task cannot be solved without
    genuine sequential memory.

    Returns:
        x: ``(n_samples, length, 1)`` float tensor.
        y: ``(n_samples,)`` long tensor with labels in ``{0,1,2,3}``.
    """
    g = torch.Generator().manual_seed(seed)
    x = noise * torch.randn(n_samples, length, 1, generator=g)

    # Two cue windows in the early part of the sequence, kept disjoint.
    p1 = torch.randint(0, length // 8, (n_samples,), generator=g)
    p2 = torch.randint(length // 8, length // 4, (n_samples,), generator=g)
    b1 = torch.randint(0, 2, (n_samples,), generator=g) * 2 - 1  # {-1, +1}
    b2 = torch.randint(0, 2, (n_samples,), generator=g) * 2 - 1

    rows = torch.arange(n_samples)
    cue_amp = 3.0  # well above the noise floor so the cues are unambiguous
    x[rows, p1, 0] = cue_amp * b1.float()
    x[rows, p2, 0] = cue_amp * b2.float()

    # Label = 2*(bit1 is +) + (bit2 is +)  ->  {0,1,2,3}
    y = ((b1 > 0).long() * 2 + (b2 > 0).long()).long()
    return x, y


# --------------------------------------------------------------------------- #
# Sequential MNIST
# --------------------------------------------------------------------------- #
def make_smnist(train: bool, root: str = "./data") -> TensorDataset:
    """Sequential MNIST as length-784 scalar sequences. Needs torchvision."""
    try:
        from torchvision import datasets, transforms
    except ImportError as exc:  # pragma: no cover - exercised only without extra
        raise ImportError(
            "The 'smnist' dataset requires torchvision. "
            "Install it with:  pip install torchvision"
        ) from exc

    tfm = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    ds = datasets.MNIST(root=root, train=train, download=True, transform=tfm)
    # Materialise once into tensors: (N, 784, 1) sequences.
    x = ds.data.float().div(255.0).sub(0.1307).div(0.3081)
    x = x.view(x.shape[0], 28 * 28, 1)
    y = ds.targets.long()
    return TensorDataset(x, y)


# --------------------------------------------------------------------------- #
# Unified entry point
# --------------------------------------------------------------------------- #
def get_dataloaders(
    dataset: str,
    batch_size: int = 64,
    seed: int = 0,
    **kwargs,
) -> Tuple[DataLoader, DataLoader, dict]:
    """Build train/test loaders and a metadata dict describing model I/O shape.

    Returns ``(train_loader, test_loader, meta)`` where ``meta`` carries
    ``d_input``, ``d_output``, and ``length`` so the caller can size the model.
    """
    if dataset == "longrange":
        length = kwargs.get("length", 128)
        noise = kwargs.get("noise", 0.1)
        n_train = kwargs.get("n_train", 4000)
        n_test = kwargs.get("n_test", 1000)
        x_tr, y_tr = make_longrange(n_train, length, noise, seed=seed)
        x_te, y_te = make_longrange(n_test, length, noise, seed=seed + 1)
        train_ds, test_ds = TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te)
        meta = {"d_input": 1, "d_output": 4, "length": length}

    elif dataset == "smnist":
        root = kwargs.get("root", "./data")
        train_ds = make_smnist(train=True, root=root)
        test_ds = make_smnist(train=False, root=root)
        # Optional subsampling to keep quick runs quick.
        limit = kwargs.get("limit_train")
        if limit:
            train_ds = TensorDataset(*train_ds[: int(limit)])
        meta = {"d_input": 1, "d_output": 10, "length": 28 * 28}

    else:
        raise ValueError(f"Unknown dataset '{dataset}' (expected 'longrange' or 'smnist')")

    # A seeded generator makes shuffling reproducible across runs.
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader, meta

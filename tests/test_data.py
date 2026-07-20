"""Synthetic dataset: shapes, label logic, determinism, and loader plumbing."""

import torch

from hwssm.data import get_dataloaders, make_longrange


def test_longrange_shapes_and_label_range():
    x, y = make_longrange(200, length=64, seed=0)
    assert x.shape == (200, 64, 1)
    assert y.shape == (200,)
    assert int(y.min()) >= 0 and int(y.max()) <= 3


def test_longrange_is_deterministic():
    x1, y1 = make_longrange(50, length=64, seed=42)
    x2, y2 = make_longrange(50, length=64, seed=42)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)


def test_longrange_all_four_classes_present():
    _, y = make_longrange(2000, length=64, seed=1)
    assert set(y.tolist()) == {0, 1, 2, 3}


def test_label_matches_cue_signs():
    # The two strongest-magnitude taps are the cues; their signs define the label.
    x, y = make_longrange(500, length=64, seed=3)
    seq = x[:, :, 0]
    # Indices of the two largest-|value| positions per sequence.
    top2 = seq.abs().topk(2, dim=1).indices.sort(dim=1).values
    rows = torch.arange(seq.shape[0])
    b1 = seq[rows, top2[:, 0]] > 0  # earlier cue
    b2 = seq[rows, top2[:, 1]] > 0  # later cue
    expected = (b1.long() * 2 + b2.long())
    assert torch.equal(expected, y)


def test_get_dataloaders_metadata():
    tr, te, meta = get_dataloaders("longrange", batch_size=32, n_train=128, n_test=64)
    assert meta == {"d_input": 1, "d_output": 4, "length": 128}
    xb, yb = next(iter(tr))
    assert xb.shape[0] == 32 and xb.shape[2] == 1

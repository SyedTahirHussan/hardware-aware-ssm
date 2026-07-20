"""Command-line interface: ``hwssm train`` and ``hwssm benchmark``.

Everything routes through a YAML config so experiments are declarative and
reproducible; command-line flags exist only for the handful of knobs you tweak
between runs (config path, epochs, output directory).
"""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

from .utils import get_device, load_yaml, set_seed


def _apply_overrides(cfg: dict, epochs: Optional[int], quick: bool) -> dict:
    if epochs is not None:
        cfg.setdefault("train", {})["epochs"] = epochs
    if quick:
        # A fast smoke path: tiny data, one epoch, a short noise axis.
        cfg.setdefault("train", {})["epochs"] = 1
        cfg.setdefault("data", {})
        if cfg["data"].get("dataset") == "longrange":
            cfg["data"]["n_train"] = 512
            cfg["data"]["n_test"] = 256
        cfg["noise_levels"] = [0.0, 1.0, 2.0]
        cfg["n_repeats"] = 2
    return cfg


def cmd_benchmark(args: argparse.Namespace) -> None:
    from .benchmark.sweep import run_benchmark

    cfg = load_yaml(args.config)
    cfg = _apply_overrides(cfg, args.epochs, args.quick)
    run_benchmark(cfg, device=get_device(), outdir=args.outdir, verbose=not args.quiet)


def cmd_train(args: argparse.Namespace) -> None:
    from .analog.crossbar import DeviceConfig
    from .data import get_dataloaders
    from .models.ssm import S4DClassifier
    from .training.trainer import train

    cfg = load_yaml(args.config)
    cfg = _apply_overrides(cfg, args.epochs, args.quick)
    set_seed(cfg.get("seed", 0))
    device = get_device()

    train_loader, test_loader, meta = get_dataloaders(seed=cfg.get("seed", 0), **cfg["data"])
    hw = args.hardware_aware
    device_cfg = DeviceConfig(enabled=hw, **cfg.get("device", {})) if hw else DeviceConfig()
    model = S4DClassifier(
        d_input=meta["d_input"], d_output=meta["d_output"],
        device_cfg=device_cfg, **cfg["model"],
    )
    hist = train(model, train_loader, test_loader, device, **cfg.get("train", {}))
    print(json.dumps({"best_acc": hist["best_acc"]}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hwssm", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", "-c", required=True, help="Path to a YAML config.")
    common.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    common.add_argument("--quick", action="store_true", help="Fast smoke settings.")

    pb = sub.add_parser("benchmark", parents=[common], help="Run the full noise sweep.")
    pb.add_argument("--outdir", default="outputs", help="Where to write results/plots.")
    pb.add_argument("--quiet", action="store_true")
    pb.set_defaults(func=cmd_benchmark)

    pt = sub.add_parser("train", parents=[common], help="Train a single model.")
    pt.add_argument("--hardware-aware", action="store_true", help="Train through the device.")
    pt.set_defaults(func=cmd_train)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

"""Train a vendored ``beast`` ResNet-AE on extracted video frames.

Wraps ``beast.api.Model.from_config`` with brainwide-style CLI args. Reads PNGs
from ``--input_dir`` (the per-(eid, view) directory that ``extract_frames.py``
populates) and writes the trained run to ``--output_dir`` so the downstream
extractor (``extract_latents.py``) can ``Model.from_dir`` it directly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.beast.api.model import Model
from src.beast.io import apply_config_overrides, load_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a ResNet-AE on sparse training frames.")
    p.add_argument("--eid", type=str, required=True, help="IBL session id (used only for logging)")
    p.add_argument("--input_dir", type=Path, required=True,
                   help="directory of PNG frames for this (eid, view)")
    p.add_argument("--output_dir", type=Path, required=True,
                   help="run output directory; *best.ckpt + config.yaml land here")
    p.add_argument("--config", type=Path, required=True, help="path to resnet_ae.yaml")
    p.add_argument(
        "--views", nargs="*", default=None, metavar="VIEW",
        help="restrict training frames to these camera view subdirs (e.g. left right); "
             "default = every view found under --input_dir",
    )
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--nodes", type=int, default=None)
    p.add_argument(
        "--overrides", nargs="*", default=None, metavar="KEY=VALUE",
        help="dot-path config overrides, e.g. training.num_epochs=200",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"--input_dir {args.input_dir} does not exist or is not a directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    config = load_config(args.config)
    if args.overrides:
        config = apply_config_overrides(config, args.overrides)
    config["data"]["data_dir"] = str(args.input_dir)
    if args.views:
        config["data"]["views"] = list(args.views)
    if args.gpus is not None:
        config["training"]["num_gpus"] = args.gpus
    if args.nodes is not None:
        config["training"]["num_nodes"] = args.nodes

    print(f"[{args.eid}] training on {args.input_dir} -> {args.output_dir}")
    model = Model.from_config(config)
    model.train(output_dir=args.output_dir)


if __name__ == "__main__":
    main()

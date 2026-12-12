################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
from pathlib import Path

import yaml

from tace.lightning import apply_finetune, export_tace, load_tace, merge_finetune
from tace.lightning.finetune import METHODS, targets


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inspect or merge TACE fine-tuning weights."
    )
    parser.add_argument(
        "-m", "--model", required=True, help="Eager checkpoint or model name"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--type", choices=METHODS, help="Generate a method template")
    action.add_argument("--config", type=Path, help="Fine-tuning YAML for a dry run")
    action.add_argument("--merge", action="store_true", help="Export ordinary weights")
    parser.add_argument(
        "--dry-run", action="store_true", help="Inspect without writing"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="Template or merged model path"
    )
    args = parser.parse_args()
    if args.merge and args.dry_run:
        parser.error("--merge cannot be combined with --dry-run")
    if args.output and (args.dry_run or not (args.type or args.merge)):
        parser.error("--output requires --type or --merge without --dry-run")
    return args


def main():
    args = parse_args()
    model = load_tace(args.model, "cpu", strict=True, use_ema=True)
    if hasattr(model, "compiled_model") or any(
        hasattr(layer, "conv_weights") for layer in model.modules()
    ):
        raise ValueError("Use the original eager checkpoint for fine-tuning.")
    if args.merge:
        if not hasattr(model, "finetune_config"):
            raise ValueError("The model has no active fine-tuning plan.")
        output = args.output or Path(args.model + "-merged.pt")
        if output.suffix != ".pt":
            raise ValueError("Merged model must use the .pt extension.")
        if output.exists():
            raise FileExistsError(output)
        export_tace(merge_finetune(model), str(output))
        print(f"Saved merged weights to {output}")
        return

    config = args.config
    if args.type:
        config = {"type": args.type}
        if args.type in ("lora", "dora"):
            config.update(rank=4, alpha=8, element_aware=False, expert_aware=True)
        elif args.type == "freeze":
            config.update(target="interaction", layers=[0])
    if config is not None or not hasattr(model, "finetune_config"):
        merge_finetune(model)
        apply_finetune(model, config)
    print(yaml.safe_dump(model.finetune_config, sort_keys=False))
    print(f"{'Module':48} {'Trainable':>14} {'Total':>14}")
    for target in (
        "node_embedding",
        "edge_embedding",
        "edge_update",
        "interaction",
        "node_update",
        "product",
        "readout",
    ):
        for name, layer in targets(model, target, None):
            trained = sum(p.numel() for p in layer.parameters() if p.requires_grad)
            size = sum(p.numel() for p in layer.parameters())
            print(f"{name:48} {trained:14,d} {size:14,d}")
    total = sum(
        p.numel()
        for name, p in model.named_parameters()
        if "ft_adapters" not in name.split(".")
    )
    trained = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable: {trained:,} / {total:,} base parameters ({trained / total:.2%})")
    if args.type and not args.dry_run:
        path = args.output or Path("finetune_config.yaml")
        with path.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        print(
            f"Saved {path}. Use tace-train -cn tace.yaml finetune_from_model={args.model} finetune={path}"
        )


if __name__ == "__main__":
    main()

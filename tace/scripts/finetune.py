################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
from pathlib import Path

import yaml

from tace import export_tace, load_tace
from tace.training.finetune import (
    FINETUNE_CONFIG,
    METHODS,
    apply_finetune,
    finetune_summary,
    load_finetune_config,
    merge_finetune,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=f"Validate {FINETUNE_CONFIG} and show trainable parameters. "
        "Without this file, TACE uses full fine-tuning."
    )
    parser.add_argument(
        "-m", "--model", required=True, help="Eager checkpoint or model name"
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--type", choices=METHODS, help=f"Create {FINETUNE_CONFIG}")
    action.add_argument(
        "--merge", action="store_true", help="Export merged .pt weights"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Merged weights (default: MODEL-merged.pt)",
    )
    args = parser.parse_args()
    if args.merge:
        args.output = args.output or Path(f"{args.model}-merged.pt")
    elif args.output is not None:
        parser.error("--output requires --merge")
    return args


def main():
    args = parse_args()
    if args.type:
        config = {"type": args.type}
        if args.type in ("lora", "dora"):
            config.update(rank=4, alpha=8, element_aware=False, expert_aware=True)
        elif args.type == "freeze":
            config.update(target="interaction", layers=[0])
        with FINETUNE_CONFIG.open("x", encoding="utf-8") as handle:
            yaml.safe_dump(config, handle, sort_keys=False)
        print(f"Saved {FINETUNE_CONFIG}. Set this field in tace.yaml:")
        print(f"finetune_from_model: {args.model}")
        print(f"Check: tace-finetune -m {args.model}")
        print("Run: tace-train -cn tace.yaml")
        return

    model = load_tace(args.model, "cpu", strict=True, use_ema=True, execution="eager")
    if hasattr(model, "compiled_model"):
        raise ValueError("Use the original eager checkpoint for fine-tuning.")
    if args.merge:
        if not hasattr(model, "finetune_config"):
            raise ValueError("The model has no active fine-tuning plan.")
        if args.output.suffix != ".pt":
            raise ValueError("Merged model must use the .pt extension.")
        if args.output.exists():
            raise FileExistsError(args.output)
        export_tace(merge_finetune(model), args.output)
        print(f"Saved merged weights to {args.output}")
        return

    config, source = load_finetune_config()
    apply_finetune(merge_finetune(model), config)
    print(f"Fine-tuning: {source}")
    print(finetune_summary(model))


if __name__ == "__main__":
    main()

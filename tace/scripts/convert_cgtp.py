################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
from pathlib import Path

from tace import export_tace, load_tace
from tace.checkpoint import convert_cgtp
from tace.checkpoint.foundations import tace_foundations


def main():
    parser = argparse.ArgumentParser(
        description="Convert equivalent CGTP interactions without retraining.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-m",
        "--model",
        required=True,
        help="Model file or registered foundation model name",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default=None,
        help="Model dtype; omitted to preserve the stored precision",
    )
    parser.add_argument("--device", default="cpu", help="Conversion device")
    parser.add_argument(
        "--implementation",
        choices=["auto", "o2", "o3", "co3", "w6j", "w6j_cgtp"],
        default="auto",
        help="Target CGTP implementation",
    )
    args = parser.parse_args()

    path = Path(args.model)
    name = path.name if args.model in tace_foundations else path.stem
    output = path.with_name(f"{name}-converted.pt")
    if output.exists():
        parser.error(f"Output already exists: {output}")

    model = load_tace(
        args.model, device=args.device, dtype=args.dtype, execution="eager"
    )
    converted = convert_cgtp(model, args.implementation)
    export_tace(converted, str(output))
    print(f"Converted model saved to: {output}")


if __name__ == "__main__":
    main()

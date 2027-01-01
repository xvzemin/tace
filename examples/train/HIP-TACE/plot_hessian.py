################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase.db import connect
from matplotlib.patches import Rectangle


def plot(blocks, symbols, output):
    n = len(symbols)
    hessian = blocks.reshape(n, n, 3, 3).transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    block = hessian[:3, 3:6]
    limit = np.abs(hessian).max()
    colors = dict(cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
    figure, (full, pair) = plt.subplots(1, 2, figsize=(7.2, 3.4), layout="constrained")
    image = full.imshow(hessian, **colors)
    full.set(
        title=f"Full Hessian ({3 * n} × {3 * n})",
        xlabel="Coordinate jβ",
        ylabel="Coordinate iα",
    )
    full.add_patch(
        Rectangle((2.5, -0.5), 3, 3, facecolor="none", edgecolor="black", lw=1.5)
    )
    pair.imshow(block, **colors)
    pair.set(
        title="Atom pair (0, 1)",
        xlabel=f"Atom 1 · {symbols[1]}",
        ylabel=f"Atom 0 · {symbols[0]}",
    )
    pair.set_xticks(range(3), labels=list("xyz"))
    pair.set_yticks(range(3), labels=list("xyz"))
    for (a, b), value in np.ndenumerate(block):
        pair.text(
            b,
            a,
            f"{value:.1f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.55 * limit else "black",
        )
    figure.colorbar(image, ax=[full, pair], label="eV/Å²", shrink=0.75)
    figure.savefig(output, dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot a reference Hessian and its first off-diagonal atom-pair block."
    )
    parser.add_argument(
        "database", type=Path, help="ASE database produced by download_HORM.py"
    )
    parser.add_argument("--id", type=int, default=1, help="ASE row ID (starts at 1)")
    parser.add_argument("--output", default="hessian.png")
    args = parser.parse_args()
    row = connect(args.database).get(id=args.id)
    plot(row.data["direct_hessian"], row.symbols, args.output)

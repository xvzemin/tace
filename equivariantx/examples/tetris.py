"""Classify eight Tetris shapes with independently chosen interaction and product operators."""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import torch
from e3nn import o3
from matplotlib.colors import LightSource, ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
from torch import nn

from equivariantx import o2
from equivariantx import o3 as spherical
from equivariantx.examples.operators import (
    INTERACTIONS,
    LABELS,
    PRODUCTS,
    BinaryProduct,
    Interaction,
    hidden_irreps,
    planar_irreps,
    radial_basis,
    sphere_rule,
)
from equivariantx.examples.plotting import (
    plt,
    read_table,
    save_figure,
    save_table,
    style,
)

SHAPES = (
    [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, 1, 0)],
    [(0, 0, 0), (0, 0, 1), (1, 0, 0), (1, -1, 0)],
    [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)],
    [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 0, 3)],
    [(0, 0, 0), (0, 0, 1), (0, 1, 0), (1, 0, 0)],
    [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0)],
    [(0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 1)],
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (2, 1, 0)],
)
NAMES = ("Chiral +", "Chiral −", "Square", "Line", "Corner", "L", "T", "Z")


def dataset(device):
    positions = torch.tensor(SHAPES, dtype=torch.get_default_dtype(), device=device)
    targets = positions.new_zeros(8, 7)
    targets[0, 0], targets[1, 0] = 1, -1
    targets[2:, 1:] = torch.eye(6, device=device)
    return positions - positions.mean(1, keepdim=True), targets


def rotate(positions):
    matrix = o3.rand_matrix(
        len(positions), device=positions.device, dtype=positions.dtype
    )
    return positions @ matrix.transpose(1, 2)


def classify(prediction, targets):
    distances, labels = (
        (prediction[:, None] - targets).square().sum(-1).topk(2, largest=False)
    )
    margin = distances[:, 1] - distances[:, 0]
    tied = margin <= 8 * torch.finfo(prediction.dtype).eps * distances[:, 1].clamp_min(
        1
    )
    return labels[:, 0].masked_fill(tied, -1)


class PlanarNodeProduct(nn.Module):
    """Lift a local O(2) bilinear node product to O(3) by averaging over axes."""

    def __init__(self, hidden, channels, backend):
        super().__init__()
        degree = hidden.lmax
        self.encode = spherical.TransposeIrrepsLayout(
            hidden, source="mul_ir", target="ir_mul", backend=backend
        )
        self.decode = spherical.TransposeIrrepsLayout(
            hidden, source="ir_mul", target="mul_ir", backend=backend
        )
        self.frame = o2.LocalFrame(hidden, backend=backend)
        local = planar_irreps(degree, channels)
        self.reduce = o2.Linear(self.frame.irreps_out, local, backend=backend)
        self.product = BinaryProduct(
            "o2", local, local, local, "uuu", backend, external=False
        )
        self.expand = o2.Linear(local, self.frame.irreps_out, backend=backend)
        # Input, input and output rotations have total degree at most 3L.
        axes, weights = sphere_rule(3 * degree)
        packed = (
            o2.WignerD(degree, degree, backend="torch").double().forward_packed(axes)
        )
        self.register_buffer("frames", packed)
        self.register_buffer("weights", weights)

    def forward(self, x, y):
        n, q = len(x), len(self.weights)
        frames = self.frames.expand(n, -1, -1).reshape(n * q, -1)

        def local(value):
            value = self.encode(value)[:, None].expand(-1, q, -1).reshape(n * q, -1)
            return self.reduce(self.frame.to_local(value, frames))

        z = self.expand(self.product(local(x), local(y)))
        z = self.frame.to_global(z, frames).reshape(n, q, -1)
        return self.decode((z * self.weights[None, :, None]).sum(1))


class Product(nn.Module):
    """Couple two learned projections of the same atom's post-interaction features."""

    def __init__(self, method, hidden, channels, backend):
        super().__init__()
        self.left, self.right = (
            spherical.Linear(hidden, hidden),
            spherical.Linear(hidden, hidden),
        )
        self.planar = method == "o2"
        self.op = (
            PlanarNodeProduct(hidden, channels, backend)
            if self.planar
            else BinaryProduct(
                method, hidden, hidden, hidden, "uuu", backend, external=False
            )
        )
        self.linear = spherical.Linear(hidden, hidden)

    def forward(self, features):
        a, b = self.left(features), self.right(features)
        if self.planar:
            z = self.op(a, b)
        else:
            z = self.op.output(self.op(self.op.left(a), self.op.right(b)))
        return self.linear(z)


class Network(nn.Module):
    """Element embedding, message passing, node products and graph readout."""

    def __init__(self, interaction, product, degree, channels, layers, backend):
        super().__init__()
        self.hidden = hidden_irreps(degree, channels)
        self.embedding = nn.Embedding(1, channels)
        self.interactions = nn.ModuleList(
            Interaction(interaction, self.hidden, backend) for _ in range(layers)
        )
        self.products = nn.ModuleList(
            Product(product, self.hidden, channels, backend) for _ in range(layers)
        )
        self.readout = spherical.Linear(self.hidden, "0o + 6x0e", biases=True)

    def forward(self, positions):
        delta = positions[:, None, :, :] - positions[:, :, None, :]
        distance2 = delta.square().sum(-1)
        graph, target, source = ((distance2 > 0) & (distance2 < 1.1**2)).nonzero(
            as_tuple=True
        )
        v = delta[graph, target, source]
        index = torch.stack((4 * graph + source, 4 * graph + target))
        radial = radial_basis(v, 2.0)
        scalar = self.embedding(index.new_zeros(4 * len(positions)))
        x = nn.functional.pad(scalar, (0, self.hidden.dim - scalar.shape[1]))
        for interaction, product in zip(self.interactions, self.products):
            x = x + interaction(x, v, index, radial) / math.sqrt(2)
            x = (x + product(x)) / math.sqrt(2)
        return self.readout(x).reshape(-1, 4, 7).sum(1) / 2


def train(args, device, backend, interaction, product, seed):
    pos, targets = dataset(device)
    torch.manual_seed(seed)
    model = Network(
        interaction, product, args.lmax, args.channels, args.layers, backend
    ).to(device, pos.dtype)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # All operator pairs see identical rotations, independently of parameter count.
    torch.manual_seed(seed + 10000)
    test = rotate(pos.repeat(args.rotations, 1, 1))
    labels = torch.arange(8, device=device).repeat(args.rotations)
    rows = []
    for step in range(args.steps + 1):
        if step:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = model(rotate(pos[1:]))
            loss = (prediction - targets[1:]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"{LABELS[interaction]}/{LABELS[product]}: non-finite training loss at step {step}"
                )
            loss.backward()
            optimizer.step()
        if step % args.eval_every and step != args.steps:
            continue
        model.eval()
        with torch.no_grad():
            pred = model(test)
            classes = classify(pred, targets)
            hits = classes == labels
            rows.append(
                dict(
                    interaction=interaction,
                    product=product,
                    seed=seed,
                    step=step,
                    accuracy=hits.float().mean().item(),
                    ambiguous_fraction=(classes < 0).float().mean().item(),
                    heldout_accuracy=hits[::8].float().mean().item(),
                    rounded_accuracy=(pred.round() == targets[labels])
                    .all(-1)
                    .float()
                    .mean()
                    .item(),
                    mse=(pred - targets[labels]).square().mean().item(),
                    parameters=sum(p.numel() for p in model.parameters()),
                    lmax=args.lmax,
                    channels=args.channels,
                    layers=args.layers,
                    rotations=args.rotations,
                    lr=args.lr,
                    backend=backend,
                    dtype=args.dtype,
                )
            )
    with torch.no_grad():
        canon = model(pos)
        sign = targets.new_tensor([-1, 1, 1, 1, 1, 1, 1])
        symmetry = dict(
            rotation_error=(pred - canon.repeat(args.rotations, 1)).abs().max().item(),
            inversion_error=(model(-pos) - canon * sign).abs().max().item(),
            permutation_error=(model(pos[:, [2, 0, 3, 1]] + 0.3) - canon)
            .abs()
            .max()
            .item(),
        )
    print(
        f"{LABELS[interaction]} × {LABELS[product]}  seed={seed}  accuracy={100 * rows[-1]['accuracy']:.1f}%"
        f"  held-out mirror={100 * rows[-1]['heldout_accuracy']:.1f}%",
        flush=True,
    )
    return rows, dict(rows[-1], **symmetry)


def plot(rows, final, output):
    fig = plt.figure(figsize=(11.2, 6.3), layout="constrained")
    grid = fig.add_gridspec(2, 1, height_ratios=(1, 2.6))
    shapes = grid[0].subgridspec(1, 8)
    shape_colors = plt.rcParamsDefault["axes.prop_cycle"].by_key()["color"]
    light = LightSource(azdeg=135, altdeg=55)
    pair = fig.add_subplot(shapes[:2], aspect="equal", xlim=(-1, 1), ylim=(-0.5, 0.5))
    pair.set_axis_off()
    pair.add_patch(
        Rectangle((-0.66, -0.27), 1.32, 0.56, fill=False, ec="#7f7f7f", lw=0.8)
    )
    pair.add_patch(
        FancyBboxPatch(
            (-0.043, -0.21),
            0.086,
            0.42,
            boxstyle="round,pad=0,rounding_size=0.03",
            fc="#ddebf0",
            ec="#758992",
            lw=1.1,
        )
    )
    for y in (-0.06, 0.06):
        pair.plot(
            (-0.024, 0.024),
            (y - 0.028, y + 0.028),
            color="white",
            lw=1.3,
            solid_capstyle="round",
        )
    for k, coords in enumerate(SHAPES):
        xyz = np.asarray(coords)
        if k < 2:
            ax = pair.inset_axes(
                (0.09 + 0.32 * k, 0, 0.5, 1), projection="3d", proj_type="ortho"
            )
            ax.patch.set_visible(False)
            # Proper rotations put the two shapes in screen-mirrored poses.
            xyz = xyz * (-1, -1, 1) if k == 0 else xyz[:, (1, 0, 2)] * (1, -1, 1)
            ax.view_init(25, -135)
        else:
            ax = fig.add_subplot(shapes[k], projection="3d", proj_type="ortho")
            ax.view_init(24, -55)
        xyz = xyz - xyz.min(axis=0)
        voxels = np.zeros(xyz.max(0) + 1, dtype=bool)
        voxels[tuple(xyz.T)] = True
        ax.voxels(
            voxels,
            facecolors=shape_colors[k],
            edgecolors="#293038",
            linewidth=0.6,
            lightsource=light,
        )
        for axis, size in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), voxels.shape):
            axis(size / 2 - 1.9, size / 2 + 1.9)
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
        ax.set_title(NAMES[k], fontsize=9, pad=0)
    panels = grid[1].subgridspec(1, 2, width_ratios=(1.35, 1))
    curves, matrix = fig.add_subplot(panels[0]), fig.add_subplot(panels[1])
    pairs = list(dict.fromkeys((r["interaction"], r["product"]) for r in rows))
    if any(i not in INTERACTIONS for i, _ in pairs):
        raise ValueError(
            "Unrecognized interaction. Rerun the experiment for O(2)-CGTP and O(2)-Linear."
        )
    grouped = len(pairs) > 8
    groups = list(dict.fromkeys(i for i, _ in pairs)) if grouped else pairs
    for group_index, group in enumerate(groups):
        accuracy_by_step = {}
        for r in rows:
            key = r["interaction"] if grouped else (r["interaction"], r["product"])
            if key == group:
                accuracy_by_step.setdefault(r["step"], []).append(r["accuracy"])
        steps = sorted(accuracy_by_step)
        curves.plot(
            steps,
            [100 * np.mean(accuracy_by_step[s]) for s in steps],
            lw=1.8,
            marker=("o", "s", "^", "D", "v", "P", "X", "*")[group_index],
            markersize=3.5,
            markerfacecolor="white",
            markevery=(group_index % 3, max(3, len(steps) // 6)),
            label=LABELS[group] if grouped else " / ".join(LABELS[m] for m in group),
        )
    style(curves, "a   Rotated-shape classification")
    curves.set(xlabel="Optimizer step", ylabel="Mean accuracy (%) ↑", ylim=(-3, 104))
    curves.legend(
        frameon=False,
        ncol=2,
        fontsize=8,
        title="Interaction (products pooled)" if grouped else "Interaction / product",
    )
    ix, px = (
        [m for m in INTERACTIONS if any(i == m for i, _ in pairs)],
        [m for m in PRODUCTS if any(p == m for _, p in pairs)],
    )
    z = np.full((len(ix), len(px)), np.nan)
    for i, p in pairs:
        z[ix.index(i), px.index(p)] = 100 * np.mean(
            [r["accuracy"] for r in final if (r["interaction"], r["product"]) == (i, p)]
        )
    # Convert the neutral CIELAB lightness ramp to sRGB.
    lightness = 98 - 50 * np.linspace(0, 1, 1025) ** 1.4
    gray = 1.055 * ((lightness + 16) / 116) ** (3 / 2.4) - 0.055
    graphite = ListedColormap(np.column_stack((gray, gray, gray)), name="graphite")
    heatmap = matrix.imshow(
        np.ma.masked_invalid(z),
        vmin=0,
        vmax=100,
        cmap=graphite.with_extremes(bad="#ededed"),
        aspect="auto",
        interpolation="nearest",
    )
    bar = fig.colorbar(
        heatmap,
        ax=matrix,
        fraction=0.04,
        pad=0.035,
        ticks=(0, 50, 75, 100),
        format="%d%%",
    )
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8)
    for (i, j), v in np.ndenumerate(z):
        matrix.text(
            j,
            i,
            "—" if np.isnan(v) else f"{v:.1f}".removesuffix(".0") + "%",
            ha="center",
            va="center",
            color="white" if heatmap.to_rgba(v)[0] < 0.479 else "#101820",
            fontsize=9,
        )
    matrix.set(
        xticks=range(len(px)),
        xticklabels=[LABELS[v] for v in px],
        yticks=range(len(ix)),
        yticklabels=[LABELS[v] for v in ix],
        xlabel="Product",
        ylabel="Interaction",
    )
    matrix.set_title("b   Final accuracy", loc="left", fontsize=11, fontweight="bold")
    fig.suptitle(
        f"Tetris  |  7 training shapes · 8 evaluation shapes · L={final[0]['lmax']} · C={final[0]['channels']} · {final[0]['layers']} blocks",
        fontsize=13,
        fontweight="bold",
    )
    save_figure(fig, output / "tetris")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--interaction", nargs="+", choices=INTERACTIONS, default=list(INTERACTIONS)
    )
    p.add_argument(
        "--product",
        nargs="+",
        choices=PRODUCTS,
        help="Compare every selected pair; by default both O(2) interactions use the O(2) product.",
    )
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--lmax", type=int, default=2)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--rotations", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", choices=("cuda", "torch"))
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--output", type=Path, default=Path("results/eqx/tetris"))
    p.add_argument(
        "--plot-only",
        action="store_true",
        help="Redraw the learning curves and accuracy matrix from --output.",
    )
    args = p.parse_args()
    if args.plot_only:
        plot(
            read_table(args.output / "learning_curves.csv", step=int, accuracy=float),
            read_table(args.output / "classification.csv", accuracy=float),
            args.output,
        )
        return
    device = torch.device(args.device)
    backend = args.backend or ("cuda" if device.type == "cuda" else "torch")
    if backend == "cuda" and device.type != "cuda":
        p.error("the CUDA backend requires a CUDA device")
    if (
        min(
            args.channels,
            args.lmax,
            args.layers,
            args.steps,
            args.eval_every,
            args.rotations,
            args.lr,
        )
        <= 0
    ):
        p.error(
            "model sizes, learning rate and training/evaluation counts must be positive"
        )
    torch.set_default_dtype(getattr(torch, args.dtype))
    torch.set_float32_matmul_precision("highest")
    if device.type == "cpu":
        torch.set_num_threads(1)
    pairs = (
        itertools.product(args.interaction, args.product)
        if args.product
        else (
            (i, "o2" if i in ("o2_cgtp", "o2_linear") else i) for i in args.interaction
        )
    )
    rows, final = [], []
    for i, j in pairs:
        for seed in args.seeds:
            history, result = train(args, device, backend, i, j, seed)
            rows.extend(history)
            final.append(result)
            save_table(args.output / "learning_curves.csv", rows)
            save_table(args.output / "classification.csv", final)
    plot(rows, final, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

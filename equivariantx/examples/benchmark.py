"""Time equivalent CGTP implementations and alternative tensor-product families.

Exact rows must reproduce the same e3nn map before timing. Family rows need
not have equal expressivity, parameter counts, or storage. Gaunt omits odd
angular-sum couplings; matrix factors tie paths; O(2)-Linear applies a single
source-only local map without a gate and is not an arbitrary binary TP.
Aligned CGTP uses one axis per edge but multiple axes for an arbitrary tensor.
Wigner 6j uses a fixed unit third input here, not a magnetic convolution.
ICTP and ICTD both take and return full irreducible tensors in Cartesian space.
Each exact interaction keeps one channel block per path through scatter.
A binary product does not measure gather/scatter or radial/graph fusion. Even a
complete interaction is not an end-to-end benchmark: fix the architecture,
weights, requested derivatives and hardware to compare deployed MLIPs.
"""

import argparse
import statistics
import time
from pathlib import Path

import torch
from e3nn import o3

from equivariantx import co3
from equivariantx.examples.operators import (
    EXACT,
    INTERACTIONS,
    LABELS,
    PRODUCTS,
    BinaryProduct,
    Interaction,
    hidden_irreps,
    instructions,
    planar_irreps,
    radial_basis,
)
from equivariantx.examples.plotting import (
    plt,
    read_table,
    save_figure,
    save_table,
    style,
)
from equivariantx.o3 import harmonic_irreps
from equivariantx.o3.paths import generate_paths

SUITES = {
    "exact": {"conv": EXACT, "tp": EXACT},
    "families": {"conv": INTERACTIONS, "tp": PRODUCTS},
}
STAGES = {
    "forward": "Forward",
    "fb": "Forward + backward",
    "fdb": "Forward + backward + double backward",
}


def measure(fn, inputs, stage, args):
    values = [x.detach().requires_grad_(stage != "forward") for x in inputs]

    def run():
        with torch.set_grad_enabled(stage != "forward"):
            result = fn(*values)
            if stage != "forward":
                g = torch.autograd.grad(
                    result.square().mean(), values, create_graph=stage == "fdb"
                )
                if stage == "fdb":
                    torch.autograd.grad(sum(t.sum() for t in g), values)

    def sync():
        if values[0].is_cuda:
            torch.cuda.synchronize(values[0].device)

    for _ in range(args.warmup):
        run()
    sync()
    times = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        run()
        sync()
        times.append(1000 * (time.perf_counter() - start))
    return statistics.median(times)


def graph(args, device):
    # Distinct non-self neighbours; no assumptions about proximity in this timing graph.
    target = torch.arange(args.nodes, device=device).repeat_interleave(args.neighbors)
    offsets = torch.randperm(args.nodes - 1, device=device)[: args.neighbors] + 1
    source = (target + offsets.repeat(args.nodes)) % args.nodes
    pos = torch.rand(args.nodes, 3, device=device)
    return torch.stack((source, target)), pos[source] - pos[target]


def sweep(args, device, dtype, backend):
    rows = []
    for degree in args.lmax:
        torch.manual_seed(args.seed)
        hidden = hidden_irreps(degree, args.channels)
        angular = harmonic_irreps(degree)
        right = o3.Irreps([(args.rhs_channels, ir) for _, ir in angular])
        mode = "uvu" if args.rhs_channels == 1 else "uuu"
        reference = o3.TensorProduct(
            hidden,
            right,
            hidden,
            instructions(hidden, right, hidden, mode),
            internal_weights=False,
            shared_weights=False,
        ).to(device, dtype)
        path_spec = generate_paths(hidden, hidden, angular)
        paths, path_irreps = path_spec
        reference_edge = o3.TensorProduct(
            hidden,
            angular,
            path_irreps,
            paths,
            internal_weights=False,
            shared_weights=False,
        ).to(device, dtype)
        linears = Interaction("cgtp", hidden, backend, path_spec=path_spec).to(
            device, dtype
        )
        index, vectors = graph(args, device)
        radial = radial_basis(vectors, 2.0)
        nodes = torch.randn(args.nodes, hidden.dim, device=device)
        x, y, w = [
            torch.randn(args.batch, d, device=device)
            for d in (hidden.dim, right.dim, reference.weight_numel)
        ]
        with torch.no_grad():
            target_tp = reference(x, y, w)
            features = linears.up(nodes)
            aggregated = nodes.new_zeros(args.nodes, path_irreps.dim)
            for start in range(0, len(vectors), 256):
                section = slice(start, start + 256)
                source, target = index[:, section]
                message = reference_edge(
                    features[source],
                    linears.harmonics(vectors[section]),
                    linears.radial(radial[section]),
                )
                aggregated.index_add_(0, target, message)
            target_conv = linears.down(aggregated)
            del aggregated, message
        for workload in args.workloads:
            methods = dict.fromkeys(
                m
                for suite in args.suites
                for m in SUITES[suite][workload]
                if not args.methods or m in args.methods
            )
            for method in methods:
                torch.manual_seed(args.seed + 1)
                if workload == "tp":
                    left, other = (
                        (
                            planar_irreps(degree, args.channels),
                            planar_irreps(degree, args.rhs_channels),
                        )
                        if method == "o2"
                        else (hidden, right)
                    )
                    op = BinaryProduct(
                        method, left, other, left, mode, backend, external=True
                    ).to(device, dtype)
                    if method == "o2":
                        inputs = (
                            torch.randn(args.batch, left.dim, device=device),
                            torch.randn(args.batch, other.dim, device=device),
                        )
                    else:
                        inputs = (op.left(x), op.right(y))
                    weights = (
                        w
                        if method in EXACT
                        else torch.randn(args.batch, op.weight_numel, device=device)
                    )
                    inputs = (*inputs, weights)
                    fn, decode, expected = op, op.output, target_tp
                    input_dim, rhs_dim = inputs[0].shape[1], inputs[1].shape[1]
                else:
                    op = Interaction(
                        method,
                        hidden,
                        backend,
                        path_spec=path_spec if method in EXACT else None,
                    ).to(device, dtype)
                    shared = ("up", "down", "radial") if method in EXACT else ("up",)
                    with torch.no_grad():
                        for name in shared:
                            for param, ref in zip(
                                getattr(op, name).parameters(),
                                getattr(linears, name).parameters(),
                                strict=True,
                            ):
                                param.copy_(ref)

                    def fn(x, v, r):
                        return op(x, v, index, r)

                    features, expected = nodes, target_conv
                    if op.cartesian:
                        encode = co3.ChangeOfBasis(hidden, backend=backend).to(
                            device, dtype
                        )
                        features, expected = encode(nodes), encode(target_conv)
                    inputs = (features, vectors, radial)
                    decode = torch.nn.Identity()
                    input_dim, rhs_dim = features.shape[-1], 3
                with torch.no_grad():
                    observed = decode(fn(*inputs))
                    if not observed.isfinite().all():
                        raise ValueError(
                            f"Non-finite result: {workload}/{LABELS[method]}"
                        )
                    error = None
                    if method in EXACT:
                        error = (observed - expected).abs().max().item()
                        tol = 3e-4 if dtype == torch.float32 else 2e-9
                        torch.testing.assert_close(
                            observed,
                            expected,
                            atol=tol,
                            rtol=tol,
                            msg=lambda s: f"{workload}/{LABELS[method]}: {s}",
                        )
                for stage in args.stages:
                    ms = measure(fn, inputs, stage, args)
                    print(
                        f"L={degree} {workload:4} {LABELS[method]} {stage:7} {ms:9.3f} ms",
                        flush=True,
                    )
                    for suite in args.suites:
                        if method in SUITES[suite][workload]:
                            rows.append(
                                dict(
                                    suite=suite,
                                    workload=workload,
                                    method=method,
                                    stage=stage,
                                    lmax=degree,
                                    channels=args.channels,
                                    rhs_channels=args.rhs_channels
                                    if workload == "tp"
                                    else 1,
                                    nodes=args.nodes,
                                    edges=index.shape[1],
                                    batch=args.batch,
                                    input_dim=input_dim,
                                    rhs_dim=rhs_dim,
                                    output_dim=observed.shape[-1],
                                    paths=len(paths)
                                    if workload == "conv" and method in EXACT
                                    else None,
                                    down_weights=op.down.weight_numel
                                    if workload == "conv"
                                    else None,
                                    weights=op.weight_numel,
                                    max_abs_error=error,
                                    median_ms=ms,
                                    device=torch.cuda.get_device_name(device)
                                    if device.type == "cuda"
                                    else "cpu",
                                    backend=backend,
                                    dtype=args.dtype,
                                    warmup=args.warmup,
                                    repeats=args.repeats,
                                    seed=args.seed,
                                )
                            )
                save_table(args.output / "timings.csv", rows)
    return rows


def plot(rows, output):
    if any(r["method"] not in SUITES[r["suite"]][r["workload"]] for r in rows):
        raise ValueError(
            "Timings include an obsolete method for this workload. Rerun the affected benchmark."
        )
    settings = rows[0]
    suites, workloads, stages = [
        list(dict.fromkeys(r[k] for r in rows)) for k in ("suite", "workload", "stage")
    ]
    degrees = sorted({r["lmax"] for r in rows})
    colors = dict(zip(LABELS, plt.get_cmap("tab10").colors))
    for stage in stages:
        fig, axes = plt.subplots(
            len(suites),
            len(workloads),
            squeeze=False,
            figsize=(5.0 * len(workloads), 3.0 * len(suites) + 0.8),
            layout="constrained",
        )
        for i, suite in enumerate(suites):
            for j, workload in enumerate(workloads):
                ax = axes[i, j]
                title = "Same CGTP" if suite == "exact" else "Operator families"
                style(
                    ax,
                    f"{chr(97 + i * len(workloads) + j)}   {title} · "
                    + (
                        "complete interaction"
                        if workload == "conv"
                        else "arbitrary tensors"
                    ),
                )
                for method in SUITES[suite][workload]:
                    selected = sorted(
                        (
                            r
                            for r in rows
                            if (r["suite"], r["workload"], r["method"], r["stage"])
                            == (suite, workload, method, stage)
                        ),
                        key=lambda r: r["lmax"],
                    )
                    if selected:
                        ax.plot(
                            [r["lmax"] for r in selected],
                            [r["median_ms"] for r in selected],
                            "o-",
                            color=colors[method],
                            label=LABELS[method],
                            ms=4,
                        )
                ax.set(
                    xlabel="Maximum degree / order",
                    ylabel="Median wall time (ms) ↓",
                    yscale="log",
                    xticks=degrees,
                )
                ax.legend(frameon=False, fontsize=8, ncol=2)
        fig.suptitle(
            f"{STAGES[stage]}  |  {settings['device']} · {settings['dtype']} · {settings['backend']}\n"
            f"C={settings['channels']}    N={settings['nodes']}    E={settings['edges']}    tensor pairs={settings['batch']}",
            fontsize=11,
        )
        save_figure(fig, output / stage)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    p.add_argument(
        "--workloads", nargs="+", choices=("conv", "tp"), default=["conv", "tp"]
    )
    p.add_argument("--methods", nargs="+", choices=LABELS)
    p.add_argument("--stages", nargs="+", choices=STAGES, default=["forward"])
    p.add_argument("--lmax", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--channels", type=int, default=64)
    p.add_argument(
        "--rhs-channels",
        type=int,
        help="Arbitrary right tensor multiplicity: 1 or --channels (default).",
    )
    p.add_argument("--nodes", type=int, default=128)
    p.add_argument("--neighbors", type=int, default=12)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", choices=("torch", "cuda"))
    p.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    p.add_argument("--output", type=Path, default=Path("results/eqx/benchmark"))
    p.add_argument(
        "--plot-only", action="store_true", help="Redraw timings.csv from --output."
    )
    args = p.parse_args()
    if args.plot_only:
        plot(
            read_table(args.output / "timings.csv", lmax=int, median_ms=float),
            args.output,
        )
        return
    if args.rhs_channels is None:
        args.rhs_channels = args.channels
    if args.rhs_channels not in (1, args.channels):
        p.error("--rhs-channels must be 1 or match --channels")
    device = torch.device(args.device)
    backend = args.backend or ("cuda" if device.type == "cuda" else "torch")
    if backend == "cuda" and device.type != "cuda":
        p.error("the CUDA backend requires a CUDA device")
    if (
        min(*args.lmax, args.batch, args.repeats, args.channels, args.neighbors) < 1
        or args.warmup < 0
        or args.neighbors >= args.nodes
    ):
        p.error("positive sizes, 0 < neighbors < nodes and nonnegative warmup required")
    available = {m for s in args.suites for w in args.workloads for m in SUITES[s][w]}
    for method in args.methods or ():
        if method not in available:
            p.error(
                f"{LABELS[method]} is unavailable for the selected suites and workloads"
            )
    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cpu":
        torch.set_num_threads(1)
    print(__doc__, flush=True)
    rows = sweep(args, device, dtype, backend)
    plot(rows, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()

################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import itertools
import logging
import math
from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch import nn

from equivariantx.nn import SampleConvWeights, SplineConvWeights
from equivariantx.nn.conv_weights import fit_conv_weights

from .linear import mlpLinear
from .mlp import BatchMLPV1
from .physical_basis import ExpWeightedjnSphericalBesselBasis, SpacePhysicalBasis


def conv_weights_options(value):
    """Read an inference method or its YAML configuration."""
    directory = Path.cwd()
    if isinstance(value, (str, Path)) and str(value) not in ("spline", "sample"):
        path = Path(value)
        if path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("conv_weights must be 'spline', 'sample' or a YAML file.")
        directory = path.resolve().parent
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(value, str):
        value = {"type": value}
    if not isinstance(value, dict) or value.get("type") not in ("spline", "sample"):
        raise ValueError("conv_weights.type must be 'spline' or 'sample'.")
    method = value["type"]
    keys = {"type", "segments_per_angstrom", "validate"}
    if method == "sample":
        keys.add("num_channels")
    if extra := value.keys() - keys:
        raise ValueError(f"Unknown {method} conv_weights options: {sorted(extra)}")
    options = {"segments_per_angstrom": 32 if method == "spline" else 16, **value}
    if method == "sample":
        options.setdefault("num_channels", 7)
        if type(options["num_channels"]) is not int or options["num_channels"] < 1:
            raise ValueError("num_channels must be a positive integer.")
    rate = options["segments_per_angstrom"]
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("segments_per_angstrom must be finite and positive.")
    if "validate" in options:
        check = options["validate"]
        metrics = {"force_mae", "force_max", "energy_mae_per_atom", "stress_mae"}
        if (
            not isinstance(check, dict)
            or not isinstance(check.get("structures"), (str, Path))
            or not check.keys() & metrics
            or check.keys() - metrics - {"structures"}
        ):
            raise ValueError(
                "validate requires structures and at least one E/F/S error limit."
            )
        for metric in check.keys() & metrics:
            if (
                type(check[metric]) not in (int, float)
                or not math.isfinite(check[metric])
                or check[metric] < 0
            ):
                raise ValueError(f"validate.{metric} must be finite and nonnegative.")
        options["validate"] = {**check, "structures": directory / check["structures"]}
    return options


def dense_features(features):
    if isinstance(features, tuple):
        return torch.cat([v if i is None else v[i] for v, i in features], -1)
    return features


def hidden_features(network, features, selected=None):
    if isinstance(network, BatchMLPV1):
        x = dense_features(features)
        views = []
        for branch, (start, width, _) in zip(network.branches, network.sections):
            group = x[:, start : start + width]
            if network.context_features:
                group = torch.cat((group, x[:, -network.context_features :]), -1)
            views.append(hidden_features(branch, group))
        result = torch.cat(views, -1)
    elif len(network.mlp) == 1:
        result = dense_features(features)
    elif selected is not None and not isinstance(
        network.mlp[-2], (nn.LayerNorm, nn.RMSNorm)
    ):
        last = -2 if isinstance(network.mlp[-2], mlpLinear) else -3
        linear = network.mlp[last]
        if isinstance(linear, mlpLinear):
            x = dense_features(network.mlp[:last](features))
            columns = linear.get_weight().T[selected]
            chosen = torch.bmm(columns, x.unsqueeze(-1)).squeeze(-1)
            if linear.bias is not None:
                chosen = chosen + linear.bias[selected]
            return chosen if last == -2 else network.mlp[-2](chosen)
        # Channel normalization requires the full vector before selection.
        prefix = network.mlp[:-2](features)
        return network.mlp[-2](prefix.gather(-1, selected))
    else:
        result = network.mlp[:-1](features)
    return result if selected is None else result.gather(-1, selected)


class FinalProjection(nn.Module):
    def __init__(self, network, scope):
        super().__init__()
        if scope == "affine":
            self.mlp = network.mlp[1:]
            self.num_layers = network.num_layers - 1
            return
        if isinstance(network, BatchMLPV1):
            last = [branch.mlp[-1] for branch in network.branches]
            weight = torch.block_diag(*(head.get_weight().detach() for head in last))
            bias = (
                None
                if last[0].bias is None
                else torch.cat([head.bias.detach() for head in last])
            )
            if network.output_order is not None:
                weight = weight.index_select(1, network.output_order)
                if bias is not None:
                    bias = bias.index_select(0, network.output_order)
            head = mlpLinear(*weight.shape, alpha=1.0, bias=bias is not None)
            head.weight = nn.Parameter(weight, requires_grad=False)
            if bias is not None:
                head.bias = nn.Parameter(bias, requires_grad=False)
        else:
            head = network.mlp[-1]
        self.mlp = nn.Sequential(head)
        self.num_layers = 1

    def forward(self, features):
        return self.mlp(features)


class FrozenRadialHead(nn.Module):
    def __init__(
        self, network, scope, pairing, num_elements, cutoff, buffers, offsets=()
    ):
        super().__init__()
        self.scope, self.pairing, self.num_elements = scope, pairing, num_elements
        self.cutoff = cutoff
        self.table = (
            SplineConvWeights(buffers[0], cutoff)
            if len(buffers) == 1
            else SampleConvWeights(buffers[0], cutoff, *buffers[1:])
        )
        self.final = (
            FinalProjection(network, scope) if scope in ("hidden", "affine") else None
        )
        if offsets:
            self.register_buffer("source_offset", offsets[0])
            self.register_buffer("target_offset", offsets[1])

    def forward(self, distance, source, target, features, network):
        if self.training:
            raise RuntimeError(
                "Frozen convolution weights are for inference; load the original checkpoint to train."
            )
        if self.pairing == "ordered":
            pair = source * self.num_elements + target
        elif self.pairing == "symmetric":
            hi = torch.maximum(source, target)
            pair = hi * (hi + 1) // 2 + torch.minimum(source, target)
        else:
            pair = torch.zeros_like(source)
        raw = features[0][0] if isinstance(features, tuple) else features
        if isinstance(self.table, SampleConvWeights):
            ids = self.table.selected(distance, pair)
            channels = (
                hidden_features(network, features, ids)
                if self.scope == "hidden"
                else raw.gather(-1, ids)
            )
            result = self.table.reconstruct(distance, pair, channels)
        else:
            result = self.table(distance, pair)
        if self.scope == "affine":
            return (result + self.target_offset[target]) + self.source_offset[source]
        if self.scope == "features" and isinstance(features, tuple):
            return ((result, None), *features[1:])
        return result

    def pack(self):
        return {
            "scope": self.scope,
            "pairing": self.pairing,
            "num_elements": self.num_elements,
            "cutoff": self.cutoff,
            "buffers": tuple(self.table.buffers()),
            "offsets": (self.source_offset, self.target_offset)
            if self.scope == "affine"
            else (),
        }


def convolution_network(owner):
    plan = getattr(owner, "conv_weights", None)
    return (
        plan.final if plan is not None and plan.final is not None else owner.edge_info
    )


def radial_owners(model):
    from .spherical.node import SphericalTensorNodeEmbedding

    root = model.readout_fn
    rep = root.representation
    for idx, (owner, update) in enumerate(zip(rep.interactions, rep.edge_updates)):
        yield f"interaction.{idx}", rep, owner, update
    if isinstance(rep.node_embedding, SphericalTensorNodeEmbedding):
        yield "node_embedding", rep, rep.node_embedding, None
    pair = getattr(root, "pair_representation", None)
    if pair is not None:
        for idx, owner in enumerate(pair.interactions):
            yield f"pair.{idx}", pair, owner, None


def radial_fit_error(curve, buffers, cutoff, intervals):
    table = (
        SplineConvWeights(buffers[0], cutoff)
        if len(buffers) == 1
        else SampleConvWeights(buffers[0], cutoff, *buffers[1:])
    )
    grid = torch.arange(intervals, device=buffers[0].device, dtype=torch.float64)
    r = (
        (grid[:, None] + grid.new_tensor([0.0, 0.37, 0.81, 1.0])) * (cutoff / intervals)
    ).flatten()
    pair = torch.zeros_like(r, dtype=torch.long)

    def difference(x):
        h = curve(x)
        y = (
            table(x, pair)
            if len(buffers) == 1
            else table(x, pair, h.to(buffers[0].dtype))
        )
        return y.double() - h

    with torch.enable_grad():
        error, derivative = torch.autograd.functional.jvp(
            difference, r, torch.ones_like(r)
        )
    result = torch.stack((error.abs().amax(), derivative.abs().amax()))
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite radial fit or derivative between grid points.")
    return result


def fit_head(rep, owner, update, name, options):
    from .spherical.edge import Element2EdgeUpdate

    spatial = update is not None
    node = name == "node_embedding"
    number = len(rep.atomic_numbers)
    network = owner.edge_info
    device = next(network.parameters()).device
    dtype = next(network.parameters()).dtype
    basis = deepcopy(rep.radial_basis).double()
    z = torch.as_tensor(rep.atomic_numbers, device=device, dtype=torch.long)
    cutoff = float(basis.cutoff_fn.cutoff)
    intervals = max(1, math.ceil(cutoff * options["segments_per_angstrom"]))
    count = options.get("num_channels")
    depends = basis.use_distance_transform or isinstance(
        basis.radial_fn, (ExpWeightedjnSphericalBesselBasis, SpacePhysicalBasis)
    )
    ordered = isinstance(update, Element2EdgeUpdate) or (
        not spatial and (not node or owner.element_dependent)
    )
    pairing = "ordered" if ordered else "symmetric" if depends else "shared"

    def pair_count(kind):
        return (
            number**2
            if kind == "ordered"
            else number * (number + 1) // 2
            if kind == "symmetric"
            else 1
        )

    width = (
        sum(b.mlp[-1].in_dim for b in network.branches)
        if isinstance(network, BatchMLPV1)
        else network.mlp[-1].in_dim
    )
    # Above the per-head table budget, interpolate the shared spatial prefix and
    # leave all nonlinear element conditioning online. Never drop element pairs.
    scope = "hidden"
    if (
        ordered
        and pair_count(pairing)
        * intervals
        * width
        * (4 + (count or 0))
        * torch.finfo(dtype).bits
        // 8
        > 128 * 1024**2
    ):
        scope, pairing = "features", "symmetric" if depends else "shared"
    offsets = ()
    spatial_map = None
    if (
        scope == "features"
        and not isinstance(network, BatchMLPV1)
        and len(network.mlp) > 1
    ):
        scope = "affine"
        first = network.mlp[0]
        if spatial:
            left, right = update.target_embedding.weight, update.source_embedding.weight
        elif node:
            left = right = owner.node_embedding(torch.arange(number, device=device))
        else:
            left = right = torch.eye(number, device=device, dtype=dtype)
        bank = first.get_weight().detach().double()
        dw = bank.size(0) - left.size(1) - right.size(1)
        spatial_map, wl, wr = bank.split((dw, left.size(1), right.size(1)), 0)
        a, b = left.detach().double() @ wl, right.detach().double() @ wr
        if first.bias is not None:
            a = a + first.bias.detach().double()
        offsets = (b, a) if spatial else (a, b)
        offsets = tuple(t.to(dtype) for t in offsets)
    embed = deepcopy(rep.edge_embedding).double() if spatial else None
    edge_update = deepcopy(update).double() if spatial and scope == "hidden" else None
    scalar = (
        deepcopy(owner.node_embedding).double()
        if node and ordered and scope == "hidden"
        else None
    )
    mlp = deepcopy(network).double() if scope == "hidden" else None
    pairs = (
        itertools.product(range(number), repeat=2)
        if pairing == "ordered"
        else ((lo, hi) for hi in range(number) for lo in range(hi + 1))
        if pairing == "symmetric"
        else [(0, 0)]
    )
    banks = []
    errors = []
    for source, target in pairs:
        types = z.new_tensor([source, target])

        def curve(distance):
            index = torch.arange(2, device=device)[:, None].expand(2, distance.numel())
            value, envelope = basis(distance[:, None], types, index, z)
            if spatial:
                value = embed(None, types, value, index, envelope)
            if scope != "hidden":
                return value
            if spatial:
                value = dense_features(edge_update(None, types, value, index, envelope))
            elif ordered:
                elements = (
                    scalar(types)
                    if node
                    else torch.eye(number, device=device, dtype=torch.float64)[types]
                )
                value = torch.cat((value, elements[index[0]], elements[index[1]]), -1)
            return hidden_features(mlp, value)

        bank = fit_conv_weights(
            curve, cutoff, intervals, device=device, dtype=dtype, num_channels=count
        )
        errors.append(radial_fit_error(curve, bank, cutoff, intervals))
        banks.append(bank)
    value_err, slope_err = torch.stack(errors).amax(0).tolist()
    logging.info(
        "conv_weights %s: %s, %d intervals, %d %s table(s), scope=%s, max fitted-channel |error|=%.3g, |slope error|=%.3g/A",
        name,
        options["type"],
        intervals,
        len(banks),
        pairing,
        scope,
        value_err,
        slope_err,
    )
    buffers = [torch.cat(parts) for parts in zip(*banks)]
    if spatial_map is not None:
        buffers[0] = (buffers[0].double() @ spatial_map).to(dtype)
        if count is not None:
            buffers[2] = (buffers[2].double() @ spatial_map).to(dtype)
    return FrozenRadialHead(
        network, scope, pairing, number, cutoff, buffers, offsets
    ).eval()


def restore_conv_weights(model, packed):
    owners = {name: owner for name, _, owner, _ in radial_owners(model)}
    if owners.keys() != packed.keys():
        raise ValueError("Stored convolution heads do not match the model.")
    for name, settings in packed.items():
        owner = owners[name]
        owner.conv_weights = FrozenRadialHead(owner.edge_info, **settings).eval()
    return model.eval().requires_grad_(False)


def prepare_conv_weights(model, value):
    """Prepare frozen spatial convolution weights for eager inference or export.

    Parameters
    ----------
    model : TensorModel
        Eager inference model with its final parameter values and dtype.
    value : str, pathlib.Path or dict
        ``"spline"``, ``"sample"``, or the corresponding YAML settings.

    Returns
    -------
    TensorModel
        The model with its radial inference heads installed.

    Examples
    --------
    >>> from tace.lightning import load_tace
    >>> model = prepare_conv_weights(load_tace("model.pt"), "spline")  # doctest: +SKIP
    """
    from .adapter import TensorModel

    if not isinstance(model, TensorModel) or hasattr(model, "compiled_model"):
        raise ValueError(
            "Prepare --conv-weights on the eager checkpoint before AOTI export."
        )
    options = conv_weights_options(value)
    owners = list(radial_owners(model))
    if not owners or any(hasattr(owner, "conv_weights") for _, _, owner, _ in owners):
        raise ValueError("Expected an eager model without frozen convolution heads.")
    model.eval()
    validate = options.pop("validate", None)
    if validate:
        from ase.io import iread
        from torch_geometric.data import Batch

        from tace.dataset.graph import from_atoms
        from tace.dataset.quantity import KeySpecification

        targets = model.get_target_property()
        embedding = list(model.get_embedding_property())
        if (
            "noncollinear_magnetic_forces" in targets
            and "initial_noncollinear_magmoms" not in embedding
        ):
            embedding.append("initial_noncollinear_magmoms")
        keyspec = KeySpecification.from_defaults()
        graphs = [
            from_atoms(
                model.get_torch_element(),
                atoms,
                model.get_cutoff(),
                max_neighbors=model.get_max_neighbors(),
                keyspec=keyspec,
                target_property=targets,
                embedding_property=embedding,
                training=False,
                neighborlist_backend="ase",
            )
            for atoms in iread(validate["structures"], index=":")
        ]
        if not graphs:
            raise ValueError("No validation structures were read.")

        def predictions():
            results = []
            device = next(model.parameters()).device
            for graph in graphs:
                batch = Batch.from_data_list([graph]).to(device)
                with torch.enable_grad():
                    output = model(batch.to_dict())
                row = {
                    k: output[k].detach().to("cpu", torch.float64)
                    for k in ("energy", "forces", "stress")
                    if k in output and output[k] is not None
                }
                if "energy" in row:
                    row["energy"] = row["energy"] / graph.num_nodes
                results.append(row)
            return results

        baseline = predictions()
    for attempt in range(4):
        try:
            for name, rep, owner, update in owners:
                owner.conv_weights = fit_head(rep, owner, update, name, options)
            if not validate:
                return model.requires_grad_(False)
            current = predictions()
            errors = {}
            for prop, metric in (
                ("energy", "energy_mae_per_atom"),
                ("forces", "force_mae"),
                ("stress", "stress_mae"),
            ):
                values = [
                    (a[prop] - b[prop]).abs().flatten()
                    for a, b in zip(current, baseline)
                    if prop in a and prop in b
                ]
                if values:
                    delta = torch.cat(values)
                    errors[metric] = delta.mean().item()
                    if prop == "forces":
                        errors["force_max"] = delta.max().item()
            logging.info(
                "conv_weights validation (%d structures): %s", len(graphs), errors
            )
            limits = validate.keys() - {"structures"}
            if not limits <= errors.keys():
                raise ValueError(
                    f"Missing validation properties: {sorted(limits - errors.keys())}"
                )
            if all(errors[key] <= validate[key] for key in limits):
                return model.requires_grad_(False)
        except Exception:
            for _, _, owner, _ in owners:
                if hasattr(owner, "conv_weights"):
                    del owner.conv_weights
            raise
        for _, _, owner, _ in owners:
            del owner.conv_weights
        options["segments_per_angstrom"] *= 2
        if "num_channels" in options:
            options["num_channels"] += 2
    raise ValueError(f"conv_weights validation failed after four resolutions: {errors}")

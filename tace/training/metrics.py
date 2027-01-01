################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch
from torchmetrics import Metric

from ..dataset.quantity import PROPERTIES

SCALE = 1000.0  # for example, metric units from eV to meV


def metric_rows(label, name, source, counts, size):
    """Select the source and valid labels of each property row."""
    if name == "hvp":
        batch = label["batch"]
        if "hessian_nodes" in label:
            batch = batch[label["hessian_nodes"]]
        return source[batch], label["hessian_weight"].reshape(-1)[batch] > 0
    scope = PROPERTIES[name]["scope"]
    mask = label[f"{name}_weight"].reshape(-1) != 0
    if scope == "per-system":
        rows = source
    elif scope == "per-pair":
        if name == "hessian" and "hessian_graphs" in label:
            graphs = label["hessian_graphs"]
            counts, source, mask = counts[graphs], source[graphs], mask[graphs]
        pairs = counts.square()
        rows = torch.repeat_interleave(source, pairs, output_size=size)
        mask = torch.repeat_interleave(mask, pairs, output_size=size)
    else:
        graph = label["batch"]
        if scope == "per-edge":
            graph = graph[label["edge_index"][0]]
        elif scope != "per-atom":
            raise ValueError(f"Unsupported metric scope for {name}: {scope}")
        rows, mask = source[graph], mask[graph]
    if mask.shape[0] != size:
        raise ValueError(
            f"{name} weight mask length {mask.shape[0]} does not match value length {size}"
        )
    return rows, mask


class SourceMetrics(Metric):
    """Accumulate component errors by dataset and over the complete split.

    Parameters
    ----------
    prefix : str
        Split identifier.
    sources : list of str
        Source names in graph index order. Use an empty list for totals only.
    properties : list of str
        Predicted properties to evaluate.
    fidelities : list of str, optional
        Model head of each source, in the same order as ``sources``.
    """

    full_state_update = False

    def __init__(self, prefix, sources, properties, fidelities=None):
        super().__init__()
        self.prefix = prefix
        self.sources = sources
        self.fidelities = {}
        if fidelities is not None:
            for i, head in enumerate(fidelities):
                self.fidelities.setdefault(head, []).append(i)
        self.properties = list(dict.fromkeys(properties))
        self.keys = []
        for p in self.properties:
            self.keys.append(p)
            if p == "forces":
                self.keys.extend(("free_forces", "fixed_forces"))
            elif p == "hessian" and prefix != "train":
                self.keys.extend(("diagonal_hessian", "off_diagonal_hessian"))
            elif (
                p not in ("hvp", "stress", "direct_stress")
                and PROPERTIES[p]["scope"] == "per-system"
            ):
                self.keys.append(p + "_per_atom")
        self.add_state(
            "moments",
            default=torch.zeros(
                (len(self.keys), len(sources) or 1, 3), dtype=torch.float64
            ),
            dist_reduce_fx="sum",
        )

    def update(self, pred, label, *, hessian_moments=None):
        counts = label["ptr"].diff()
        source = label["source_idx"] if self.sources else torch.zeros_like(counts)
        for p in self.properties:
            if p == "hessian" and hessian_moments is not None:
                index = self.keys.index(p)
                self.moments[index : index + 3].index_add_(1, source, hessian_moments)
                continue
            if pred.get(p) is None or p not in label:
                continue
            error = pred[p].double() - label[p].double()
            rows, mask = metric_rows(label, p, source, counts, error.shape[0])
            if p == "polarization":
                lattice = label["lattice"].double()
                lattice = torch.where(
                    mask[:, None, None], lattice, torch.eye(3, device=error.device)
                )
                coords = torch.linalg.solve(lattice.mT, error.unsqueeze(-1)).squeeze(-1)
                error = torch.einsum("bi,bij->bj", coords - coords.round(), lattice)
            values = (
                error.reshape(len(rows), -1) if len(rows) else error.new_empty((0, 1))
            )
            values = torch.where(mask[:, None], values, 0)
            for key in (p, p + "_per_atom"):
                if key not in self.keys:
                    continue
                if key != p:
                    values = values / counts[:, None]
                terms = torch.stack(
                    (
                        values.abs().sum(1),
                        values.square().sum(1),
                        mask.double() * values.size(1),
                    ),
                    dim=1,
                )
                index = self.keys.index(key)
                self.moments[index].index_add_(0, rows, terms)
                if key == "hessian" and "diagonal_hessian" in self.keys:
                    sizes = counts
                    if "hessian_graphs" in label:
                        sizes = sizes[label["hessian_graphs"]]
                    pairs = sizes.square()
                    offsets = pairs.cumsum(0) - pairs
                    local = torch.arange(
                        len(rows), device=rows.device
                    ) - offsets.repeat_interleave(pairs, output_size=len(rows))
                    widths = (sizes + 1).repeat_interleave(pairs, output_size=len(rows))
                    groups = self.moments[index + 1 : index + 3]
                    group = rows + (local.remainder(widths) != 0).long() * groups.size(
                        1
                    )
                    groups.flatten(0, 1).index_add_(0, group, terms)
                if key == "forces" and "fixed" in label:
                    # Split the same component sums by (free/fixed, source).
                    groups = self.moments[index + 1 : index + 3]
                    group = rows + label["fixed"].long() * groups.size(1)
                    groups.flatten(0, 1).index_add_(0, group, terms)

    def compute(self):
        result = {}
        names = ["", *self.sources]
        groups = [self.moments.sum(1, keepdim=True)]
        if self.sources:
            groups.append(self.moments)
        for head, indices in self.fidelities.items():
            names.append(f"fidelity/{head}")
            groups.append(self.moments[:, indices].sum(1, keepdim=True))
        totals = torch.cat(groups, dim=1)
        valid = totals[..., 2] > 0
        if "forces" in self.keys:
            index = self.keys.index("forces")
            counts = totals[index : index + 3, :, 2]
            # Do not report partial splits for caches without constraint information.
            valid[index + 1 : index + 3] &= counts[0] == counts[1] + counts[2]
        valid = valid.tolist()
        for i, key in enumerate(self.keys):
            for j, name in enumerate(names):
                if not valid[i][j]:
                    continue
                prefix = f"{self.prefix}/{name}" if name else self.prefix
                absolute, squares, count = totals[i, j].unbind()
                result[f"{prefix}/{key}_mae"] = absolute / count * SCALE
                result[f"{prefix}/{key}_rmse"] = (squares / count).sqrt() * SCALE
        return result

    def format_table(self, metrics):
        """Pair MAE and RMSE, hiding duplicate single-source totals on the console."""
        if not metrics:
            return f"{self.prefix} | No labeled targets"
        values = dict(zip(metrics, torch.stack(list(metrics.values())).tolist()))
        groups = {"": "All"}
        if len(self.sources) > 1:
            for head, indices in self.fidelities.items():
                if 1 < len(indices) < len(self.sources):
                    groups[f"fidelity/{head}"] = f"Head: {head}"
            groups.update((source, f"Source: {source}") for source in self.sources)
        names = {
            "forces": "forces (all)",
            "free_forces": "forces (free)",
            "fixed_forces": "forces (fixed)",
        }
        width = max(16, *(len(names.get(k, k)) for k in self.keys))
        lines = [
            f"{self.prefix} | Errors ×{SCALE:g}",
            f"  {'Property':<{width}}  {'MAE':>13}  {'RMSE':>13}",
        ]
        for path, title in groups.items():
            prefix = f"{self.prefix}/{path}" if path else self.prefix
            rows = []
            for key in self.keys:
                base = f"{prefix}/{key}"
                if base + "_mae" in values:
                    rows.append(
                        f"  {names.get(key, key):<{width}}  "
                        f"{values[base + '_mae']:13.6f}  {values[base + '_rmse']:13.6f}"
                    )
            if rows and len(groups) > 1:
                lines.append(title)
            lines.extend(rows)
        return "\n".join(lines)

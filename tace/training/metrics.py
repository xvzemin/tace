################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch
from torchmetrics import Metric

from ..dataset.quantity import PROPERTIES

SCALE = 1000.0  # for example, metric units from eV to meV


def calculate_cps(
    f1: float, kappa_srme: float, rmsd: float, rmsd_baseline: float = 0.15
) -> float:
    """Return the Matbench Discovery combined performance score."""
    s_f1 = max(0.0, min(1.0, f1))
    s_kappa = max(0.0, 1.0 - kappa_srme / 2.0)
    if rmsd <= 0.0:
        s_rmsd = 1.0
    elif rmsd >= rmsd_baseline:
        s_rmsd = 0.0
    else:
        s_rmsd = 1.0 - rmsd / rmsd_baseline
    return 0.5 * s_f1 + 0.4 * s_kappa + 0.1 * s_rmsd


def metric_rows(label, name, source, counts, size):
    """Select the source and valid labels of each property row."""
    scope = PROPERTIES[name]["scope"]
    mask = label[f"{name}_weight"].reshape(-1) != 0
    if scope == "per-system":
        rows = source
    elif scope == "per-pair":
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
        self.keys = [
            key
            for p in self.properties
            for key in (
                [p, p + "_per_atom"]
                if PROPERTIES[p]["scope"] == "per-system"
                and p not in ("stress", "direct_stress")
                else [p]
            )
        ]
        self.add_state(
            "moments",
            default=torch.zeros(
                (len(self.keys), len(sources) or 1, 3), dtype=torch.float64
            ),
            dist_reduce_fx="sum",
        )

    def update(self, pred, label):
        counts = label["ptr"].diff()
        source = label["source_idx"] if self.sources else torch.zeros_like(counts)
        for p in self.properties:
            if p not in pred or p not in label:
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
                self.moments[self.keys.index(key)].index_add_(0, rows, terms)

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
        valid = (totals[..., 2] > 0).tolist()
        for i, key in enumerate(self.keys):
            for j, name in enumerate(names):
                if not valid[i][j]:
                    continue
                prefix = f"{self.prefix}/{name}" if name else self.prefix
                absolute, squares, count = totals[i, j].unbind()
                result[f"{prefix}/{key}_mae"] = absolute / count * SCALE
                result[f"{prefix}/{key}_rmse"] = (squares / count).sqrt() * SCALE
        return result

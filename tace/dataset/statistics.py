################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import logging
import multiprocessing
import os
import queue
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
import yaml
from ase.data import atomic_numbers
from tqdm import tqdm

from tace.dataset.dataloader import GraphDataLoader
from tace.utils.env import is_rank_0

from .catalog import isolated_atom_energies
from .element import TorchElement
from .io.store import GraphDatasetLMDB
from .quantity import get_need_property


def resolve_atomic_references(config):
    """Select neutral reference energies in eV for each head's elements."""
    heads = config.get("fidelity", [])
    if isinstance(heads, dict):
        heads = config["fidelity"] = [heads]
    for head in heads:
        numbers = head.get("atomic_numbers")
        values = head.get("atomic_energy")
        if values is None:
            values = isolated_atom_energies().get(head.get("name", "").casefold())
            if values is not None and numbers is None:
                numbers = head["atomic_numbers"] = "auto"
        if values is None and numbers is None:
            continue
        if numbers == "auto":
            if values is None:
                raise ValueError(f"{head['name']} requires explicit atomic_energy")
            # The union of training and validation elements is resolved after graph creation.
            continue
        if numbers is not None:
            if (
                not numbers
                or len(set(numbers)) != len(numbers)
                or any(type(z) is not int or not 1 <= z <= 118 for z in numbers)
            ):
                raise ValueError(f"Invalid atomic_numbers for {head['name']}")
            if config.get("atomic_numbers") and not set(numbers).issubset(
                config["atomic_numbers"]
            ):
                raise ValueError(f"{head['name']} elements exceed model.atomic_numbers")
            if values is None:
                raise ValueError(f"{head['name']} requires explicit atomic_energy")
        if isinstance(values, dict) and "file" in values:
            if set(values) != {"file", "key"}:
                raise ValueError("An atomic energy file requires exactly file and key")
            with Path(values["file"]).expanduser().open(encoding="utf-8") as stream:
                values = yaml.safe_load(stream)[values["key"]]
        if isinstance(values, list):
            numbers_to_read = numbers or config.get("atomic_numbers")
            if not numbers_to_read:
                raise ValueError("Indexed atomic energies require atomic_numbers")
            values = dict(enumerate(values))
        else:
            values = {int(atomic_numbers.get(z, z)): v for z, v in values.items()}
            numbers_to_read = numbers or values.keys()
        references = {}
        for z in numbers_to_read:
            value = values.get(z)
            if isinstance(value, dict):
                # Charge-resolved tables use the neutral atom as the reference.
                value = value.get(0, value.get("0"))
            if (
                value is None
                or not np.isfinite(float(value))
                or (numbers is not None and float(value) == 0.0)
            ):
                raise ValueError(
                    f"{head.get('name')}: missing neutral atomic energy for Z={z}"
                )
            references[z] = float(value)
        head["atomic_energy"] = references


def log_statistics_to_yaml(statistics) -> None:
    """Write all training heads together on rank zero."""
    if statistics is None or not is_rank_0():
        return
    path = Path("statistics.yaml")
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(statistics, stream, sort_keys=False, allow_unicode=True)
    temporary.replace(path)


def statistics_devices(cfg, dataset):
    """Select statistics devices, respecting the current DDP rank."""
    device = torch.device(cfg.get("misc", {}).get("device", "cpu"))
    if (
        device.type == "cuda"
        and device.index is None
        and isinstance(dataset, GraphDatasetLMDB)
        and not dataset.in_memory
    ):
        distributed = (
            dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        ) or int(os.environ.get("WORLD_SIZE", "1")) > 1
        if distributed:
            local_rank = os.environ.get("LOCAL_RANK")
            return [
                str(torch.device("cuda", int(local_rank)))
                if local_rank is not None
                else str(device)
            ]
        return [f"cuda:{index}" for index in range(torch.cuda.device_count())] or [
            str(device)
        ]
    return [str(device)]


def prepare_atomic_energies(cfg, datamodule):
    """Resolve chemical elements and isolated-atom references.

    Parameters
    ----------
    cfg : dict
        Training configuration containing model elements and fidelities.
    datamodule : GraphDataModule
        Prepared module whose complete training set supplies missing references.

    Returns
    -------
    element : TorchElement
        Element table covering both the dataset and configured references.
    atomic_energies : list of dict or None
        Energy offsets by atomic number, one mapping per fidelity.
    """
    from .dataloader import build_statistics_dataloader

    element = datamodule.element
    if "energy" not in datamodule.target_property:
        return element, None

    fidelities = cfg["model"]["config"]["fidelity"]
    references = []
    for fidelity in fidelities:
        values = fidelity.get("atomic_energy")
        assert values is None or isinstance(values, dict), (
            "You must provide each fidelity's atomic_energy or set it to null"
        )
        if fidelity.get("atomic_numbers") is not None and values is None:
            raise ValueError(f"{fidelity['name']} requires explicit atomic_energy")
        if values is not None:
            values = {int(z): float(value) for z, value in values.items()}
        references.append(values)
    missing = [index for index, values in enumerate(references) if values is None]
    for index in missing:
        logging.info(
            "Fitting atomic energy offsets from training labels for fidelity %s",
            fidelities[index]["name"],
        )
    fitted = (
        compute_atomic_energies_from_graphs(
            build_statistics_dataloader(
                cfg, datamodule.train_dataset, ["energy"], neighbors=False
            ),
            element,
            missing,
        )
        if missing
        else {}
    )
    for index, values in enumerate(references):
        if values is None:
            references[index] = fitted[index]
        else:
            references[index] = canonical_atomic_energy(values, element.zs)
            for z in fidelities[index].get("atomic_numbers") or element.zs:
                if z not in values:
                    logging.warning(
                        "Fidelity %s: No isolated atomic energy provided for Z=%s, using 0.0",
                        fidelities[index]["name"],
                        z,
                    )
    logging.info(
        "Atomic references: %d elements, heads=%s",
        len(element.zs),
        ", ".join(head["name"] for head in fidelities),
    )
    for fidelity, values in zip(fidelities, references):
        logging.debug("Atomic references for %s: %s", fidelity["name"], values)
    return element, references


def compute_statistics(cfg, datamodule, element, atomic_energies, cached=()):
    """Compute statistics for training heads not already in the statistics file.

    Parameters
    ----------
    cfg : dict
        Training configuration.
    datamodule : GraphDataModule
        Prepared module providing the statistics loader and property keys.
    element : TorchElement
        Chemical element table.
    atomic_energies : list of dict or None
        Isolated-atom energies by atomic number, one mapping per fidelity.
    cached : sequence of dict
        Existing heads in model order.

    Returns
    -------
    list of dict
        FP64 statistics, written to one YAML file on rank zero.
    """
    dataloader = datamodule.statistics_dataloader(len(cached))
    return statistics_from_loader(
        dataloader,
        element.zs,
        atomic_energies,
        target_property=datamodule.target_property,
        device=cfg.get("misc", {}).get("device", "cpu"),
        num_fidelities=len(cfg["model"]["config"]["fidelity"]),
        fidelity_names=statistics_names(datamodule),
        devices=statistics_devices(cfg, dataloader.dataset),
        cached=cached,
    )


def statistics_names(datamodule):
    heads = datamodule.cfg["model"]["config"]["fidelity"]
    names = [head["name"] for head in heads]
    if len(set(names)) != len(names):
        raise ValueError("Fidelity names must be unique.")
    return names


def load_statistics(datamodule):
    """Read the per-fidelity statistics for the training element table.

    Parameters
    ----------
    datamodule : GraphDataModule
        Prepared training and validation data.

    Returns
    -------
    list of dict or None
        Statistics for existing leading heads, or None when a full pass is required.
    """
    config = datamodule.cfg["model"]["config"]
    statistics = []
    names = statistics_names(datamodule)
    path = Path("statistics.yaml")
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if (
        not isinstance(document, dict)
        or not document
        or set(document) != set(names[: len(document)])
    ):
        return None
    for index, head in enumerate(config["fidelity"][: len(document)]):
        entry = document[names[index]]
        if not isinstance(entry, dict) or (
            entry.get("atomic_numbers") != datamodule.element.zs
            or entry.get("fidelity_idx") != index
            or entry.get("data_dtype") != "float64"
        ):
            logging.info("Incompatible elements, fidelity or precision in %s", path)
            return None
        if (
            "energy" in datamodule.target_property
            and head.get("atomic_energy") is not None
        ):
            refs = {int(z): float(v) for z, v in head["atomic_energy"].items()}
            if entry.get("atomic_energy") != {
                z: refs.get(z, 0.0) for z in datamodule.element.zs
            }:
                return None
        if len(document) < len(names):
            # The shared neighbor mean can be recovered only with complete atom counts.
            counts = entry.get("num_forces_by_element", {})
            if (
                not counts
                or sum(counts.values()) != entry.get("num_atoms")
                or not entry.get("avg_neighbors_by_element")
                or head.get("atomic_energy") is None
            ):
                return None
        statistics.append(entry)
    missing = missing_model_statistics(
        statistics, config, datamodule.target_property, datamodule.embedding_property
    )
    if missing:
        logging.info("Missing statistics: %s", ", ".join(sorted(missing)))
        return None
    logging.info("Reusing statistics for %d fidelities", len(statistics))
    return statistics


def missing_model_statistics(
    statistics: Sequence[Dict],
    model_config: Dict,
    target_property: Sequence[str],
    embedding_property: Sequence[str],
) -> set[str]:
    """Return model-requested statistics missing from any fidelity."""

    required = {"atomic_energy"} if "energy" in target_property else set()
    scale_shift = model_config.get("scale_shift", {})
    if scale_shift.get("enable") and "energy" in target_property:
        required.update(
            value
            for key in ("scale_type", "shift_type")
            if (value := scale_shift.get(key)) is not None
        )

    needed_property = get_need_property(
        list(target_property),
        list(embedding_property),
        training=True,
    )
    if "initial_noncollinear_magmoms" in needed_property:
        required.add("max_noncollinear_magmoms_norm_by_element")

    return {
        name
        for name in required
        if any(name not in fidelity_statistics for fidelity_statistics in statistics)
    }


def balanced_element_weights(
    counts: torch.Tensor,
    mean_losses: torch.Tensor,
    alpha: float = 0.5,
    minimum: float = 0.25,
    maximum: float = 4.0,
) -> torch.Tensor:
    """Recommend element weights from their loss contributions.

    The unweighted contribution of element ``z`` is estimated as
    ``counts[z] / counts.sum() * mean_losses[z]``. ``alpha=0`` leaves the loss
    unchanged, while ``alpha=1`` fully balances those contributions. The
    default ``alpha=0.5`` is a tempered compromise. Returned weights have an
    atom-count-weighted mean of one.
    """
    counts = torch.as_tensor(counts, dtype=torch.float64)
    mean_losses = torch.as_tensor(mean_losses, dtype=torch.float64)
    if counts.ndim != 1 or mean_losses.shape != counts.shape:
        raise ValueError("counts and mean_losses must be one-dimensional and aligned")
    if torch.any(counts < 0) or torch.any(mean_losses < 0):
        raise ValueError("counts and mean_losses must be non-negative")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not 0.0 < minimum <= maximum:
        raise ValueError("weight bounds must satisfy 0 < minimum <= maximum")

    present = counts > 0
    weights = torch.ones_like(counts)
    if not torch.any(present):
        return weights

    frequencies = counts[present] / counts[present].sum()
    contributions = frequencies * mean_losses[present]
    largest = contributions.max()
    if not torch.isfinite(largest) or largest <= 0:
        return weights

    epsilon = torch.finfo(contributions.dtype).eps * largest
    raw = contributions.clamp_min(epsilon).pow(-alpha)

    lower_scale = 0.0
    upper_scale = 1.0
    while torch.sum(frequencies * (raw * upper_scale).clamp(minimum, maximum)) < 1:
        upper_scale *= 2.0
    for _ in range(64):
        scale = 0.5 * (lower_scale + upper_scale)
        weighted_mean = torch.sum(frequencies * (raw * scale).clamp(minimum, maximum))
        if weighted_mean < 1:
            lower_scale = scale
        else:
            upper_scale = scale
    weights[present] = (raw * upper_scale).clamp(minimum, maximum)
    return weights


def canonical_atomic_energy(
    atomic_energy: Dict[int, float], atomic_numbers: Sequence[int]
) -> Dict[int, float]:
    values = {int(z): float(value) for z, value in atomic_energy.items()}
    return {int(z): values.get(int(z), 0.0) for z in atomic_numbers}


class GroupedMoments:
    """Numerically stable streaming moments for indexed groups."""

    def __init__(
        self, num_groups: int, num_features: int, device: torch.device
    ) -> None:
        self.num_groups = num_groups
        self.num_features = num_features
        self.count = torch.zeros(num_groups, dtype=torch.int64, device=device)
        self.mean = torch.zeros(
            (num_groups, num_features), dtype=torch.float64, device=device
        )
        self.m2 = torch.zeros_like(self.mean)

    def update(self, values: torch.Tensor, groups: torch.Tensor) -> None:
        values = values.detach().reshape(-1, self.num_features).to(torch.float64)
        groups = groups.detach().reshape(-1).to(dtype=torch.int64)
        if values.shape[0] != groups.numel():
            raise ValueError("values and groups must have the same leading dimension")
        if groups.numel() == 0:
            return

        batch_count = torch.bincount(groups, minlength=self.num_groups)
        batch_sum = torch.zeros_like(self.mean).index_add_(0, groups, values)
        batch_mean = batch_sum / batch_count.clamp_min(1).unsqueeze(-1)
        batch_m2 = torch.zeros_like(self.m2).index_add_(
            0,
            groups,
            (values - batch_mean[groups]).square(),
        )

        count = self.count + batch_count
        delta = batch_mean - self.mean
        denominator = count.clamp_min(1).to(torch.float64)
        self.mean += delta * (batch_count / denominator).unsqueeze(-1)
        self.m2 += batch_m2 + delta.square() * (
            self.count.to(torch.float64) * batch_count / denominator
        ).unsqueeze(-1)
        self.count = count

    def state(self):
        """Return owned CPU arrays, without keeping CUDA storage alive."""
        return {
            name: getattr(self, name).cpu().numpy().copy()
            for name in ("count", "mean", "m2")
        }

    def merge(self, state):
        """Combine independent grouped moments using the parallel Welford rule."""
        if isinstance(state, GroupedMoments):
            state = state.state()
        other_count = torch.as_tensor(state["count"], device=self.count.device)
        other_mean = torch.as_tensor(state["mean"], device=self.mean.device)
        other_m2 = torch.as_tensor(state["m2"], device=self.m2.device)
        if (
            other_count.shape != self.count.shape
            or other_mean.shape != self.mean.shape
            or other_m2.shape != self.m2.shape
        ):
            raise ValueError("Cannot merge moments with different group shapes")
        count = self.count + other_count
        denominator = count.clamp_min(1).to(torch.float64)
        delta = other_mean - self.mean
        self.mean += delta * (other_count / denominator).unsqueeze(-1)
        self.m2 += other_m2 + delta.square() * (
            self.count.to(torch.float64) * other_count / denominator
        ).unsqueeze(-1)
        self.count = count

    def statistics(self, group_size: Optional[int] = None, unbiased: bool = False):
        count = self.count
        mean = self.mean
        m2 = self.m2
        if group_size is not None:
            if self.num_groups % group_size:
                raise ValueError("group_size must divide num_groups")
            count_by_group = count.reshape(-1, group_size)
            mean_by_group = mean.reshape(-1, group_size, self.num_features)
            m2_by_group = m2.reshape(-1, group_size, self.num_features)
            count = count_by_group.sum(dim=1)
            mean = (mean_by_group * count_by_group.unsqueeze(-1)).sum(
                dim=1
            ) / count.clamp_min(1).unsqueeze(-1)
            m2 = (
                m2_by_group
                + count_by_group.unsqueeze(-1)
                * (mean_by_group - mean.unsqueeze(1)).square()
            ).sum(dim=1)

        denominator = count - 1 if unbiased else count
        std = torch.where(
            (denominator > 0).unsqueeze(-1),
            torch.sqrt(torch.clamp(m2 / denominator.clamp_min(1).unsqueeze(-1), min=0)),
            0.0,
        )
        rms = torch.where(
            (count > 0).unsqueeze(-1),
            torch.sqrt(
                torch.clamp(
                    m2 / count.clamp_min(1).unsqueeze(-1) + mean.square(),
                    min=0,
                )
            ),
            0.0,
        )
        return count, mean, std, rms


def by_element(values: torch.Tensor, atomic_numbers: Sequence[int]) -> Dict:
    return dict(zip(atomic_numbers, values.tolist()))


class AtomicEnergyFit:
    """Bounded, FP64 least-squares fit using incremental QR factorization."""

    def __init__(self, atomic_numbers, fidelity_indices):
        self.atomic_numbers = list(atomic_numbers)
        self.states = {int(index): [None, None, 0] for index in fidelity_indices}

    def update(self, index, counts, energies):
        counts = np.asarray(counts, dtype=np.float64).reshape(
            -1, len(self.atomic_numbers)
        )
        energies = np.asarray(energies, dtype=np.float64).reshape(-1)
        if len(counts) != len(energies):
            raise ValueError("Composition and energy counts differ.")
        if not len(counts):
            return
        previous_r, previous_target, count = self.states[index]
        if previous_r is not None:
            counts = np.concatenate((previous_r, counts), axis=0)
            energies = np.concatenate((previous_target, energies))
        q, r = np.linalg.qr(counts, mode="reduced")
        self.states[index] = [
            r,
            q.T @ energies,
            count
            + len(energies)
            - (0 if previous_target is None else len(previous_target)),
        ]

    def result(self):
        results = {}
        for index, (matrix, target, count) in self.states.items():
            if matrix is None:
                logging.warning(
                    "No energy labels for fidelity %s; using atomic energy 0.0", index
                )
                results[index] = dict.fromkeys(self.atomic_numbers, 0.0)
                continue
            rcond = np.finfo(np.float64).eps * max(count, len(self.atomic_numbers))
            solution, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=rcond)
            if rank < min(count, len(self.atomic_numbers)):
                logging.warning(
                    "Atomic-energy fit for fidelity %s is rank deficient; using the minimum-norm solution",
                    index,
                )
            results[index] = dict(zip(self.atomic_numbers, map(float, solution)))
        return results


def compute_atomic_energies_from_graphs(
    dataloader,
    element: TorchElement,
    fidelity_indices: Sequence[int],
) -> Dict[int, Dict[int, float]]:
    """Fit elemental offsets in one bounded-memory pass over graph labels."""
    fit = AtomicEnergyFit(element.zs, fidelity_indices)
    for data in dataloader:
        num_graphs = data.ptr.numel() - 1
        element_idx = element.z2idx(data["atomic_numbers"])
        counts = torch.bincount(
            data.batch * len(element) + element_idx, minlength=num_graphs * len(element)
        ).reshape(num_graphs, len(element))
        fidelity = data.get("fidelity_idx")
        if fidelity is None:
            fidelity = torch.zeros(num_graphs, dtype=torch.int64)
        fidelity = fidelity.reshape(-1)
        energy_weight = data.get("energy_weight")
        for index in fit.states:
            selected = fidelity == index
            if energy_weight is not None:
                selected &= energy_weight.reshape(-1) > 0
            fit.update(
                index,
                counts[selected].cpu().numpy(),
                data["energy"].reshape(-1)[selected].double().cpu().numpy(),
            )
    return fit.result()


class StatisticsAccumulator:
    """Mergeable FP64 moments for complete graph-dataset statistics."""

    def __init__(
        self,
        atomic_numbers,
        atomic_energies,
        target_property,
        device="cpu",
        num_fidelities=1,
    ):
        self.atomic_numbers = list(atomic_numbers)
        self.atomic_energies = atomic_energies
        self.target_property = list(target_property)
        self.num_fidelities = num_fidelities
        if self.num_fidelities < 1:
            raise ValueError("At least one fidelity must be configured")

        self.needs_energy = "energy" in self.target_property
        self.needs_forces = (
            "forces" in self.target_property or "direct_forces" in self.target_property
        )
        if self.needs_energy and (
            self.atomic_energies is None
            or len(self.atomic_energies) != self.num_fidelities
        ):
            raise ValueError("One atomic-energy mapping is required for every fidelity")

        self.device = torch.device(device)
        if self.device.type == "mps":
            logging.info(
                "Computing float64 dataset statistics on CPU; MPS has no float64 support"
            )
            self.device = torch.device("cpu")
        self.num_elements = len(self.atomic_numbers)
        self.num_node_groups = self.num_fidelities * self.num_elements
        self.element_lookup = torch.full(
            (max(self.atomic_numbers) + 1,), -1, dtype=torch.int64, device=self.device
        )
        self.element_lookup[
            torch.tensor(self.atomic_numbers, dtype=torch.int64, device=self.device)
        ] = torch.arange(self.num_elements, device=self.device)
        self.graph_counts = torch.zeros(
            self.num_fidelities, dtype=torch.int64, device=self.device
        )
        self.atom_counts = torch.zeros_like(self.graph_counts)
        self.min_fidelity = torch.full(
            (), self.num_fidelities, dtype=torch.int64, device=self.device
        )
        self.max_fidelity = torch.full((), -1, dtype=torch.int64, device=self.device)
        self.neighbor_moments = GroupedMoments(self.num_elements, 1, self.device)
        self.energy_moments = (
            GroupedMoments(self.num_fidelities, 3, self.device)
            if self.needs_energy
            else None
        )
        self.forces_moments = (
            GroupedMoments(self.num_node_groups, 4, self.device)
            if self.needs_forces
            else None
        )
        self.noncollinear_magmoms_moments = GroupedMoments(
            self.num_node_groups, 4, self.device
        )
        self.max_noncollinear_magmoms_norm = torch.zeros(
            self.num_node_groups, dtype=torch.float64, device=self.device
        )
        self.has_noncollinear_magmoms = False

        self.atomic_energy_table = None
        if self.needs_energy:
            self.atomic_energy_table = torch.tensor(
                [
                    list(canonical_atomic_energy(energy, self.atomic_numbers).values())
                    for energy in self.atomic_energies
                ],
                dtype=torch.float64,
                device=self.device,
            )

    @torch.no_grad()
    def update(self, data):
        num_graphs = data.ptr.numel() - 1
        batch = data["batch"].to(self.device, non_blocking=True)
        num_nodes = data.ptr.diff().to(self.device, non_blocking=True)
        node_atomic_numbers = data["atomic_numbers"].to(self.device, non_blocking=True)
        element_idx = self.element_lookup[node_atomic_numbers]

        fidelity_idx = data.get("fidelity_idx")
        if fidelity_idx is None:
            fidelity_idx = torch.zeros(
                num_graphs, dtype=torch.int64, device=self.device
            )
        else:
            fidelity_idx = fidelity_idx.reshape(-1).to(
                device=self.device,
                dtype=torch.int64,
                non_blocking=True,
            )
        if fidelity_idx.numel() != num_graphs:
            raise ValueError(
                "fidelity_idx must contain exactly one value per structure"
            )
        self.min_fidelity = torch.minimum(self.min_fidelity, fidelity_idx.min())
        self.max_fidelity = torch.maximum(self.max_fidelity, fidelity_idx.max())
        fidelity_idx = fidelity_idx.clamp(0, self.num_fidelities - 1)

        node_fidelity = fidelity_idx[batch]
        node_groups = node_fidelity * self.num_elements + element_idx
        self.graph_counts += torch.bincount(fidelity_idx, minlength=self.num_fidelities)
        self.atom_counts += torch.bincount(node_fidelity, minlength=self.num_fidelities)

        neighbor_counts = data.get("num_neighbors")
        if neighbor_counts is None:
            neighbor_counts = torch.bincount(
                data.edge_index[0].to(self.device, non_blocking=True),
                minlength=batch.numel(),
            )
        else:
            neighbor_counts = neighbor_counts.to(self.device, non_blocking=True)
        self.neighbor_moments.update(neighbor_counts, element_idx)

        initial_noncollinear_magmoms = data.get("initial_noncollinear_magmoms")
        if initial_noncollinear_magmoms is not None:
            self.has_noncollinear_magmoms = True
            initial_noncollinear_magmoms = initial_noncollinear_magmoms.to(
                device=self.device, dtype=torch.float64, non_blocking=True
            )
            noncollinear_magmoms_norm = torch.linalg.vector_norm(
                initial_noncollinear_magmoms, dim=-1
            )
            self.noncollinear_magmoms_moments.update(
                torch.cat(
                    (
                        initial_noncollinear_magmoms,
                        noncollinear_magmoms_norm.unsqueeze(-1),
                    ),
                    dim=-1,
                ),
                node_groups,
            )
            self.max_noncollinear_magmoms_norm.scatter_reduce_(
                0,
                node_groups,
                noncollinear_magmoms_norm.to(torch.float64),
                reduce="amax",
                include_self=True,
            )

        if self.needs_energy:
            e0_node_energy = self.atomic_energy_table[node_fidelity, element_idx]
            e0 = torch.zeros(
                num_graphs,
                dtype=e0_node_energy.dtype,
                device=self.device,
            ).index_add_(0, batch, e0_node_energy)
            batch_energy = (
                data["energy"]
                .reshape(-1)
                .to(device=self.device, dtype=torch.float64, non_blocking=True)
            )
            energy_values = torch.stack(
                (
                    batch_energy,
                    batch_energy / num_nodes,
                    (batch_energy - e0) / num_nodes,
                ),
                dim=-1,
            )
            energy_weight = data.get("energy_weight")
            valid_energy = (
                torch.ones_like(fidelity_idx, dtype=torch.bool)
                if energy_weight is None
                else energy_weight.reshape(-1).to(self.device, non_blocking=True) > 0
            )
            self.energy_moments.update(
                energy_values[valid_energy], fidelity_idx[valid_energy]
            )

        if self.needs_forces:
            forces = data.get("forces")
            if forces is None and "direct_forces" in self.target_property:
                forces = data.get("direct_forces")
            if forces is None:
                raise KeyError("Force statistics requested but no forces were found")
            forces = forces.to(
                device=self.device, dtype=torch.float64, non_blocking=True
            )
            forces_weight = data.get("forces_weight")
            if forces_weight is None and "direct_forces" in self.target_property:
                forces_weight = data.get("direct_forces_weight")
            valid_forces = (
                torch.ones_like(node_fidelity, dtype=torch.bool)
                if forces_weight is None
                else forces_weight.reshape(-1).to(self.device, non_blocking=True)[batch]
                > 0
            )
            self.forces_moments.update(
                torch.cat(
                    (
                        forces,
                        torch.linalg.vector_norm(forces, dim=-1, keepdim=True),
                    ),
                    dim=-1,
                )[valid_forces],
                node_groups[valid_forces],
            )

    def state(self):
        """Return small, owned NumPy arrays suitable for spawned processes."""
        result = {
            "min_fidelity": int(self.min_fidelity.cpu()),
            "max_fidelity": int(self.max_fidelity.cpu()),
            "has_noncollinear_magmoms": self.has_noncollinear_magmoms,
        }
        for name in ("graph_counts", "atom_counts", "max_noncollinear_magmoms_norm"):
            result[name] = getattr(self, name).cpu().numpy().copy()
        for name in (
            "neighbor_moments",
            "energy_moments",
            "forces_moments",
            "noncollinear_magmoms_moments",
        ):
            moments = getattr(self, name)
            result[name] = None if moments is None else moments.state()
        return result

    @torch.no_grad()
    def merge(self, state):
        """Merge unnormalized moments without losing within-group variance."""
        for name in ("graph_counts", "atom_counts"):
            value = getattr(self, name)
            value.add_(torch.as_tensor(state[name], device=self.device))
        self.min_fidelity = torch.minimum(
            self.min_fidelity,
            torch.as_tensor(state["min_fidelity"], device=self.device),
        )
        self.max_fidelity = torch.maximum(
            self.max_fidelity,
            torch.as_tensor(state["max_fidelity"], device=self.device),
        )
        self.has_noncollinear_magmoms |= state["has_noncollinear_magmoms"]
        self.max_noncollinear_magmoms_norm = torch.maximum(
            self.max_noncollinear_magmoms_norm,
            torch.as_tensor(state["max_noncollinear_magmoms_norm"], device=self.device),
        )
        for name in (
            "neighbor_moments",
            "energy_moments",
            "forces_moments",
            "noncollinear_magmoms_moments",
        ):
            moments = getattr(self, name)
            if moments is not None:
                moments.merge(state[name])

    def result(self, cached=()):
        """Finalize the existing per-fidelity statistics without writing files."""
        atomic_numbers = self.atomic_numbers
        atomic_energies = self.atomic_energies
        num_fidelities = self.num_fidelities
        num_elements = self.num_elements
        needs_energy = self.needs_energy
        needs_forces = self.needs_forces
        graph_counts = self.graph_counts
        atom_counts = self.atom_counts
        min_fidelity = self.min_fidelity
        max_fidelity = self.max_fidelity
        neighbor_moments = self.neighbor_moments
        energy_moments = self.energy_moments
        forces_moments = self.forces_moments
        noncollinear_magmoms_moments = self.noncollinear_magmoms_moments
        max_noncollinear_magmoms_norm = self.max_noncollinear_magmoms_norm
        has_noncollinear_magmoms = self.has_noncollinear_magmoms

        if not torch.any(neighbor_moments.count):
            raise ValueError("Cannot compute statistics from an empty training dataset")

        min_fidelity = int(min_fidelity.cpu())
        max_fidelity = int(max_fidelity.cpu())
        if min_fidelity < 0 or max_fidelity >= num_fidelities:
            raise ValueError(
                "fidelity_idx values must be in "
                f"[0, {num_fidelities - 1}], got "
                f"[{min_fidelity}, {max_fidelity}]"
            )

        graph_counts = graph_counts.cpu()
        atom_counts = atom_counts.cpu()
        _, neighbor_mean_by_element, _, _ = neighbor_moments.statistics()
        _, neighbor_mean, _, _ = neighbor_moments.statistics(group_size=num_elements)
        avg_num_neighbors = float(neighbor_mean[0, 0].cpu())
        avg_neighbors_by_element = by_element(
            neighbor_mean_by_element[:, 0].cpu(), atomic_numbers
        )

        energy_summary = None
        if needs_energy:
            energy_summary = tuple(
                value.cpu() for value in energy_moments.statistics(unbiased=True)
            )

        forces_by_element_summary = None
        forces_summary = None
        if needs_forces:
            forces_by_element_summary = tuple(
                value.reshape(num_fidelities, num_elements, -1).cpu()
                for value in forces_moments.statistics()
            )
            forces_summary = tuple(
                value.cpu()
                for value in forces_moments.statistics(group_size=num_elements)
            )

        noncollinear_magmoms_by_element_summary = None
        noncollinear_magmoms_summary = None
        if has_noncollinear_magmoms:
            noncollinear_magmoms_by_element_summary = tuple(
                value.reshape(num_fidelities, num_elements, -1).cpu()
                for value in noncollinear_magmoms_moments.statistics()
            )
            noncollinear_magmoms_summary = tuple(
                value.cpu()
                for value in noncollinear_magmoms_moments.statistics(
                    group_size=num_elements
                )
            )
            max_noncollinear_magmoms_norm = max_noncollinear_magmoms_norm.reshape(
                num_fidelities, num_elements
            ).cpu()

        per_level_stats = [
            {
                **entry,
                "avg_num_neighbors": avg_num_neighbors,
                "avg_neighbors_by_element": avg_neighbors_by_element,
            }
            for entry in cached
        ]
        for level in range(len(cached), num_fidelities):
            has_data = int(graph_counts[level]) > 0
            stats = {
                "data_dtype": "float64",
                "fidelity_idx": level,
                "available": has_data,
                "num_graphs": int(graph_counts[level]),
                "num_atoms": int(atom_counts[level]),
                "atomic_numbers": atomic_numbers,
                "avg_num_neighbors": avg_num_neighbors,
                "avg_neighbors_by_element": avg_neighbors_by_element,
            }

            if has_noncollinear_magmoms:
                (
                    mag_count_by_element,
                    mag_mean_by_element,
                    mag_std_by_element,
                    mag_rms_by_element,
                ) = (value[level] for value in noncollinear_magmoms_by_element_summary)
                _, mag_mean, mag_std, mag_rms = (
                    value[level] for value in noncollinear_magmoms_summary
                )
                rms_noncollinear_magmoms = torch.sqrt(mag_rms[:3].square().mean())
                safe_rms_noncollinear_magmoms = torch.where(
                    torch.isfinite(rms_noncollinear_magmoms)
                    & (rms_noncollinear_magmoms > 0),
                    rms_noncollinear_magmoms,
                    1.0,
                )
                rms_noncollinear_magmoms_by_element = torch.sqrt(
                    mag_rms_by_element[:, :3].square().mean(dim=-1)
                )
                safe_rms_noncollinear_magmoms_by_element = torch.where(
                    torch.isfinite(rms_noncollinear_magmoms_by_element)
                    & (rms_noncollinear_magmoms_by_element > 0),
                    rms_noncollinear_magmoms_by_element,
                    1.0,
                )
                rms_noncollinear_magmoms_norm = mag_rms[3]
                safe_rms_noncollinear_magmoms_norm = torch.where(
                    torch.isfinite(rms_noncollinear_magmoms_norm)
                    & (rms_noncollinear_magmoms_norm > 0),
                    rms_noncollinear_magmoms_norm,
                    1.0,
                )
                rms_noncollinear_magmoms_norm_by_element = mag_rms_by_element[:, 3]
                safe_rms_noncollinear_magmoms_norm_by_element = torch.where(
                    torch.isfinite(rms_noncollinear_magmoms_norm_by_element)
                    & (rms_noncollinear_magmoms_norm_by_element > 0),
                    rms_noncollinear_magmoms_norm_by_element,
                    1.0,
                )
                stats.update(
                    {
                        "mean_noncollinear_magmoms_xyz": mag_mean[:3].tolist(),
                        "std_noncollinear_magmoms_xyz": mag_std[:3].tolist(),
                        "rms_noncollinear_magmoms_xyz": mag_rms[:3].tolist(),
                        "mean_noncollinear_magmoms_norm": float(mag_mean[3]),
                        "std_noncollinear_magmoms_norm": float(mag_std[3]),
                        "max_noncollinear_magmoms_norm": float(
                            max_noncollinear_magmoms_norm[level].max()
                        ),
                        "mean_noncollinear_magmoms_xyz_by_element": by_element(
                            mag_mean_by_element[:, :3], atomic_numbers
                        ),
                        "std_noncollinear_magmoms_xyz_by_element": by_element(
                            mag_std_by_element[:, :3], atomic_numbers
                        ),
                        "rms_noncollinear_magmoms_xyz_by_element": by_element(
                            mag_rms_by_element[:, :3], atomic_numbers
                        ),
                        "mean_noncollinear_magmoms_norm_by_element": by_element(
                            mag_mean_by_element[:, 3], atomic_numbers
                        ),
                        "std_noncollinear_magmoms_norm_by_element": by_element(
                            mag_std_by_element[:, 3], atomic_numbers
                        ),
                        "rms_noncollinear_magmoms": {
                            z: float(safe_rms_noncollinear_magmoms)
                            for z in atomic_numbers
                        },
                        "rms_noncollinear_magmoms_by_element": by_element(
                            safe_rms_noncollinear_magmoms_by_element,
                            atomic_numbers,
                        ),
                        "rms_noncollinear_magmoms_norm": {
                            z: float(safe_rms_noncollinear_magmoms_norm)
                            for z in atomic_numbers
                        },
                        "rms_noncollinear_magmoms_norm_by_element": by_element(
                            safe_rms_noncollinear_magmoms_norm_by_element,
                            atomic_numbers,
                        ),
                        "max_noncollinear_magmoms_norm_by_element": by_element(
                            max_noncollinear_magmoms_norm[level], atomic_numbers
                        ),
                        "num_noncollinear_magmoms_by_element": by_element(
                            mag_count_by_element[:, 0], atomic_numbers
                        ),
                    }
                )

            if needs_energy:
                _, energy_mean, energy_std, _ = (
                    value[level] for value in energy_summary
                )
                mean_energy_per_atom = float(energy_mean[1])
                mean_delta_energy_per_atom = float(energy_mean[2])
                stats.update(
                    {
                        "mean_energy": float(energy_mean[0]),
                        "std_energy": float(energy_std[0]),
                        "atomic_energy": canonical_atomic_energy(
                            atomic_energies[level], atomic_numbers
                        ),
                        "mean_energy_per_atom": {
                            z: mean_energy_per_atom for z in atomic_numbers
                        },
                        "mean_delta_energy_per_atom": {
                            z: mean_delta_energy_per_atom for z in atomic_numbers
                        },
                    }
                )

            if needs_forces:
                (
                    forces_count_by_element,
                    forces_mean_by_element,
                    forces_std_by_element,
                    forces_rms_by_element,
                ) = (value[level] for value in forces_by_element_summary)
                _, forces_mean, forces_std, forces_rms = (
                    value[level] for value in forces_summary
                )
                rms_forces = torch.sqrt(forces_rms[:3].square().mean())
                safe_rms_forces = torch.where(
                    torch.isfinite(rms_forces) & (rms_forces > 0),
                    rms_forces,
                    1.0,
                )
                mean_squared_forces_xyz = (
                    forces_rms_by_element[:, :3].square().mean(dim=-1)
                )
                rms_forces_by_element = torch.sqrt(mean_squared_forces_xyz)
                safe_rms_forces_by_element = torch.where(
                    torch.isfinite(rms_forces_by_element) & (rms_forces_by_element > 0),
                    rms_forces_by_element,
                    1.0,
                )
                rms_forces_norm = forces_rms[3]
                safe_rms_forces_norm = torch.where(
                    torch.isfinite(rms_forces_norm) & (rms_forces_norm > 0),
                    rms_forces_norm,
                    1.0,
                )
                rms_forces_norm_by_element = forces_rms_by_element[:, 3]
                safe_rms_forces_norm_by_element = torch.where(
                    torch.isfinite(rms_forces_norm_by_element)
                    & (rms_forces_norm_by_element > 0),
                    rms_forces_norm_by_element,
                    1.0,
                )
                num_forces = forces_count_by_element[:, 0]
                alphas = (0, 0.25, 0.5, 0.75, 1.0)
                recommended_forces_element_weights = {
                    f"alpha_{alpha:g}": balanced_element_weights(
                        num_forces, mean_squared_forces_xyz, alpha=alpha
                    ).tolist()
                    for alpha in alphas
                }
                logging.debug(
                    "Force weights for fidelity %s (atomic numbers %s): %s",
                    level,
                    atomic_numbers,
                    recommended_forces_element_weights,
                )
                stats.update(
                    {
                        "mean_forces_xyz": forces_mean[:3].tolist(),
                        "std_forces_xyz": forces_std[:3].tolist(),
                        "rms_forces_xyz": forces_rms[:3].tolist(),
                        "mean_forces_norm": float(forces_mean[3]),
                        "std_forces_norm": float(forces_std[3]),
                        "mean_forces_xyz_by_element": by_element(
                            forces_mean_by_element[:, :3], atomic_numbers
                        ),
                        "std_forces_xyz_by_element": by_element(
                            forces_std_by_element[:, :3], atomic_numbers
                        ),
                        "rms_forces_xyz_by_element": by_element(
                            forces_rms_by_element[:, :3], atomic_numbers
                        ),
                        "mean_forces_norm_by_element": by_element(
                            forces_mean_by_element[:, 3], atomic_numbers
                        ),
                        "std_forces_norm_by_element": by_element(
                            forces_std_by_element[:, 3], atomic_numbers
                        ),
                        "rms_forces": {
                            z: float(safe_rms_forces) for z in atomic_numbers
                        },
                        "rms_forces_by_element": by_element(
                            safe_rms_forces_by_element, atomic_numbers
                        ),
                        "rms_forces_norm": {
                            z: float(safe_rms_forces_norm) for z in atomic_numbers
                        },
                        "rms_forces_norm_by_element": by_element(
                            safe_rms_forces_norm_by_element, atomic_numbers
                        ),
                        "num_forces_by_element": by_element(num_forces, atomic_numbers),
                        "mean_squared_forces_xyz_by_element": by_element(
                            mean_squared_forces_xyz, atomic_numbers
                        ),
                        "recommended_forces_element_weights": (
                            recommended_forces_element_weights
                        ),
                    }
                )

            if not has_data:
                logging.warning(
                    "Fidelity %s has no training structures; using neutral scale/shift "
                    "statistics and the configured atomic-energy defaults",
                    level,
                )
            per_level_stats.append(stats)

        return per_level_stats


def accumulate_statistics(dataloader, accumulator, progress=None):
    """Show local progress or send bounded-rate counts to the parent reader."""
    dataset = getattr(dataloader, "dataset", None)
    total = len(dataset) if dataset is not None else None
    processed = 0
    last_report = time.monotonic()
    reporter = None
    if progress is None:
        logging.info(
            "Computing dataset statistics on %s: %s graphs, batch_size=%s",
            accumulator.device,
            total if total is not None else "unknown number of",
            getattr(dataloader, "batch_size", "custom"),
        )
        reporter = tqdm(
            total=total,
            desc="statistics",
            unit="graph",
            disable=dist.is_available()
            and dist.is_initialized()
            and dist.get_rank() != 0,
        )
    try:
        for data in dataloader:
            accumulator.update(data)
            count = data.ptr.numel() - 1
            processed += count
            if reporter is not None:
                reporter.update(count)
            else:
                now = time.monotonic()
                if now - last_report >= 1:
                    progress(processed)
                    last_report = now
        return processed
    finally:
        if reporter is not None:
            reporter.close()
        else:
            progress(processed)


def statistics_worker(task, progress=None):
    """Read assigned immutable shards and return only compact CPU moments."""
    from .dataloader import StatisticsDataLoader
    from .io.store import GraphDatasetLMDB

    device = torch.device(task["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dataset = GraphDatasetLMDB(
        task["paths"],
        shard_lengths=task["lengths"],
        fields=task["fields"],
        cache_size=0,
        max_open_shards=task["max_open_shards"],
        readahead=True,
    )
    dataset.metadata = task["metadata"]
    if task.get("indices") is not None:
        dataset = dataset.select(task["indices"])
    try:
        loader = StatisticsDataLoader(dataset, **task["loader"])
        accumulator = StatisticsAccumulator(
            task["atomic_numbers"],
            task["atomic_energies"],
            task["target_property"],
            device=device,
            num_fidelities=task["num_fidelities"],
        )
        processed = accumulate_statistics(loader, accumulator, progress)
        if processed != len(dataset):
            raise RuntimeError(
                f"Statistics worker processed {processed} of {len(dataset)} graphs"
            )
        return accumulator.state()
    finally:
        dataset.close()


def statistics_process(index, task, messages):
    """Isolate CUDA and LMDB handles inside one spawned statistics reader."""
    try:
        state = statistics_worker(
            task,
            progress=lambda count: messages.put(("progress", index, count)),
        )
        messages.put(("result", index, state))
    except BaseException:
        messages.put(("error", index, traceback.format_exc()))


def statistics_tasks(
    dataloader,
    atomic_numbers,
    atomic_energies,
    target_property,
    num_fidelities,
    devices,
):
    """Balance whole shards by atom count, retaining sequential reads per shard."""
    from torch.utils.data import SequentialSampler

    from .io.store import GraphDatasetLMDB

    dataset = getattr(dataloader, "dataset", None)
    if not isinstance(dataset, GraphDatasetLMDB) or dataset.in_memory:
        raise ValueError("Multi-GPU statistics require an on-disk GraphDatasetLMDB")
    if (
        dataloader.batch_size is None
        or dataloader.drop_last
        or not isinstance(dataloader.sampler, SequentialSampler)
    ):
        raise ValueError("Multi-GPU statistics require complete sequential batches")
    if not len(dataset):
        raise ValueError("Cannot compute statistics from an empty training dataset")
    if any(length <= 0 for length in dataset.lengths):
        raise ValueError("Statistics shards must contain at least one graph")
    boundaries = None
    shards = list(range(len(dataset.lmdb_paths)))
    if dataset.indices is not None:
        boundaries = np.searchsorted(dataset.indices, [0, *dataset._ends])
        starts = [0, *dataset._ends[:-1]]
        shards = [i for i in shards if boundaries[i + 1] > boundaries[i]]
    devices = devices[: min(len(devices), len(shards), dataloader.batch_size)]
    partitions = [[] for _ in devices]
    loads = [0] * len(devices)
    metadata = dataset.metadata or {}
    sizes = metadata.get("shard_stats", {})
    weights = [
        int(sizes.get(path.name, {}).get("num_nodes", length))
        for path, length in zip(dataset.lmdb_paths, dataset.lengths)
    ]
    for shard in sorted(shards, key=lambda index: (-weights[index], index)):
        rank = min(range(len(loads)), key=loads.__getitem__)
        partitions[rank].append(shard)
        loads[rank] += weights[shard]

    loader_options = {
        "shuffle": False,
        "drop_last": False,
        # The statistics loader resolves its own worker count. Preserve an
        # explicit choice; large prefetched batches also consume /dev/shm.
        "num_workers": dataloader.num_workers,
        "pin_memory": dataloader.pin_memory,
        "rules": getattr(dataloader, "rules", None),
        "exclude_keys": getattr(dataloader, "exclude_keys", ()),
    }
    if dataloader.num_workers:
        loader_options["prefetch_factor"] = dataloader.prefetch_factor or 1
        # CUDA is initialized in this reader before its loader starts.
        loader_options["multiprocessing_context"] = "spawn"
    tasks = []
    base, remainder = divmod(dataloader.batch_size, len(devices))
    for rank, (device, shards) in enumerate(zip(devices, partitions)):
        shards.sort()
        indices = None
        if boundaries is not None:
            count = sum(boundaries[i + 1] - boundaries[i] for i in shards)
            indices = np.empty(count, dtype=np.int64)
            row = offset = 0
            for index in shards:
                first, last = boundaries[index : index + 2]
                indices[row : row + last - first] = (
                    dataset.indices[first:last] - starts[index] + offset
                )
                row += last - first
                offset += dataset.lengths[index]
        tasks.append(
            {
                "device": str(device),
                "paths": [str(dataset.lmdb_paths[index]) for index in shards],
                "lengths": [dataset.lengths[index] for index in shards],
                "indices": indices,
                "fields": dataset.fields,
                "metadata": {"fields": metadata.get("fields", [])},
                "max_open_shards": dataset.max_open_shards,
                "loader": dict(loader_options, batch_size=base + (rank < remainder)),
                "atomic_numbers": atomic_numbers,
                "atomic_energies": atomic_energies,
                "target_property": target_property,
                "num_fidelities": num_fidelities,
            }
        )
    return tasks


def parallel_statistics(tasks, accumulator):
    """Collect worker moments in assignment order, with no graph IPC."""
    context = multiprocessing.get_context("spawn")
    messages = context.Queue()
    processes = []
    states = [None] * len(tasks)
    completed = set()
    counts = [0] * len(tasks)
    task_sizes = [
        len(task["indices"])
        if task.get("indices") is not None
        else sum(task["lengths"])
        for task in tasks
    ]
    total = sum(task_sizes)
    logging.info(
        "Computing statistics for %d graphs on %s; global_batch=%d, "
        "independent shard readers",
        total,
        ", ".join(task["device"] for task in tasks),
        sum(task["loader"]["batch_size"] for task in tasks),
    )
    progress = tqdm(
        total=total,
        desc="statistics",
        unit="graph",
        disable=dist.is_available() and dist.is_initialized() and dist.get_rank() != 0,
    )
    try:
        for index, task in enumerate(tasks):
            process = context.Process(
                target=statistics_process,
                args=(index, task, messages),
                name=f"tace-statistics-{index}",
            )
            process.start()
            processes.append(process)
        while len(completed) < len(tasks):
            try:
                kind, index, payload = messages.get(timeout=1)
            except queue.Empty:
                for index, process in enumerate(processes):
                    if process.exitcode not in (None, 0):
                        raise RuntimeError(
                            f"Statistics worker on {tasks[index]['device']} exited "
                            f"with code {process.exitcode}"
                        )
                if all(process.exitcode is not None for process in processes):
                    raise RuntimeError(
                        "Statistics workers exited before returning all results"
                    )
            else:
                if kind == "error":
                    raise RuntimeError(
                        f"Statistics worker on {tasks[index]['device']} failed:\n{payload}"
                    )
                previous = counts[index]
                if kind == "progress":
                    counts[index] = payload
                elif kind == "result":
                    states[index] = payload
                    counts[index] = task_sizes[index]
                    completed.add(index)
                progress.update(counts[index] - previous)
        for state in states:
            accumulator.merge(state)
    finally:
        progress.close()
        for process in processes:
            if len(completed) < len(tasks) and process.is_alive():
                process.terminate()
        for process in processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
        messages.close()
        messages.join_thread()


def statistics_from_loader(
    dataloader_train: GraphDataLoader,
    atomic_numbers: List[int],
    atomic_energies: Optional[List[Dict[int, float]]],
    target_property: List[str],
    device: str = "cpu",
    num_fidelities: int = 1,
    devices: Optional[Sequence] = None,
    fidelity_names: Optional[Sequence[str]] = None,
    cached: Sequence[Dict] = (),
) -> List[Dict]:
    """Compute FP64 statistics from graph batches.

    Parameters
    ----------
    dataloader_train : GraphDataLoader
        Loader traversing the complete training set.
    atomic_numbers : list of int
        Chemical elements included in the statistics.
    atomic_energies : list of dict or None
        Isolated-atom energies by atomic number, one mapping per fidelity.
    target_property : list of str
        Training properties to summarize.
    device : str, default="cpu"
        Reduction device when ``devices`` is omitted.
    num_fidelities : int, default=1
        Number of computational fidelities.
    devices : sequence or None
        Reduction devices. Multiple devices require distinct CUDA devices and
        a sequential LMDB loader; batch size is per device.
    fidelity_names : sequence of str, optional
        Model heads in index order for a shared statistics file.
    cached : sequence of dict
        Existing leading heads excluded from the loader.

    Returns
    -------
    list of dict
        Statistics per fidelity, also written to YAML on rank zero.
    """
    if devices is None:
        selected = [torch.device(device)]
    else:
        if isinstance(devices, (str, torch.device)):
            devices = [devices]
        selected = [
            torch.device("cuda", value)
            if isinstance(value, int)
            else torch.device(value)
            for value in devices
        ]
        if not selected:
            raise ValueError("At least one statistics device must be selected")
    if len(selected) > 1:
        if any(item.type != "cuda" or item.index is None for item in selected):
            raise ValueError(
                "Multiple statistics devices must be explicit CUDA devices"
            )
        if len(set(selected)) != len(selected):
            raise ValueError("Statistics devices must be distinct")
        count = torch.cuda.device_count()
        if any(not 0 <= item.index < count for item in selected):
            raise ValueError("Statistics device is outside the visible CUDA devices")
        accumulator = StatisticsAccumulator(
            atomic_numbers, atomic_energies, target_property, "cpu", num_fidelities
        )
        tasks = statistics_tasks(
            dataloader_train,
            atomic_numbers,
            atomic_energies,
            target_property,
            num_fidelities,
            selected,
        )
        parallel_statistics(tasks, accumulator)
    else:
        accumulator = StatisticsAccumulator(
            atomic_numbers,
            atomic_energies,
            target_property,
            selected[0],
            num_fidelities,
        )
        accumulate_statistics(dataloader_train, accumulator)
    if cached:
        moments = accumulator.neighbor_moments
        counts = [
            sum(head["num_forces_by_element"][z] for head in cached)
            for z in atomic_numbers
        ]
        means = [cached[0]["avg_neighbors_by_element"][z] for z in atomic_numbers]
        # Only the first moment enters the model's neighbor normalization.
        moments.merge(
            {
                "count": counts,
                "mean": np.asarray(means, dtype=np.float64)[:, None],
                "m2": torch.zeros_like(moments.m2),
            }
        )
    statistics = accumulator.result(cached)
    if fidelity_names is not None:
        log_statistics_to_yaml(dict(zip(fidelity_names, statistics, strict=True)))
    return statistics

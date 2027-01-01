################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from collections.abc import Mapping
from typing import Dict, Iterable, List

import torch
from ase.data import (
    atomic_masses,
    atomic_names,
    atomic_numbers,
    chemical_symbols,
    ground_state_magnetic_moments,
    vdw_radii,
)
from torch import Tensor

from equivariantx.utils import atomic_number, element_mapping

ATOMIC_SYMBOLS: List[str]
ATOMIC_NUMBERS: Dict[str, int]
ATOMIC_NAMES: List[str]
ATOMIC_MASSES: List[float]
ATOMIC_MAGMOM: List[float]
ATOMIC_VDW_RADII: List[float]
ATOMIC_COVALENT_RADII: List[float]

ATOMIC_SYMBOLS = chemical_symbols
ATOMIC_NUMBERS = atomic_numbers
ATOMIC_NAMES = atomic_names
ATOMIC_NAMES[0] = "Dummy"
ATOMIC_MASSES = atomic_masses.tolist()
ATOMIC_VDW_RADII = vdw_radii.tolist()
ATOMIC_MAGMOM = ground_state_magnetic_moments.tolist()  # ground state


def element_numbers(elements):
    """Resolve a model element list without changing its row order."""
    if isinstance(elements, str):
        raise ValueError("Expected a list of elements.")
    numbers = [atomic_number(key) for key in elements]
    if not numbers or len(set(numbers)) != len(numbers):
        raise ValueError("Provide a non-empty list of distinct elements.")
    return numbers


def element_statistics(stats):
    """Normalize element tables without treating other statistics as elements."""
    result = dict(stats)
    if "atomic_numbers" in stats:
        result["atomic_numbers"] = element_numbers(stats["atomic_numbers"])
    for name, table in stats.items():
        if isinstance(table, Mapping) and (
            name.endswith("_by_element")
            or name
            in {
                "atomic_energy",
                "scale",
                "shift",
                "mean_energy_per_atom",
                "mean_delta_energy_per_atom",
                "rms_forces",
                "rms_forces_norm",
                "rms_noncollinear_magmoms",
                "rms_noncollinear_magmoms_norm",
            }
        ):
            result[name] = element_mapping(table)
    return result


class TorchElement:
    """Map atomic numbers to contiguous element indices.

    Parameters
    ----------
    zs : iterable of int or str
        Atomic numbers or chemical symbols, sorted by atomic number.
    device : torch.device or str, optional
        Device of the lookup table.
    """

    def __init__(self, zs: Iterable[int | str], *, device=None):
        self.zs = sorted(element_numbers(zs))
        self.num_elements = len(self.zs)
        table = [-1] * (max(self.zs) + 1)
        for idx, z in enumerate(self.zs):
            table[z] = idx
        self.lookup_table = torch.tensor(table, dtype=torch.int64, device=device)

    def z2idx(self, z: Tensor) -> Tensor:
        return self.lookup_table.to(z.device)[z]

    def __len__(self) -> int:
        return len(self.zs)


def build_element_lookup(atomic_numbers: Iterable[int | str]) -> TorchElement:
    """Build an element table from the dataset's atomic numbers."""
    return TorchElement(atomic_numbers)


def __getattr__(name):
    if name == "ATOMIC_COVALENT_RADII":
        from tace.models.physical_prior import get_covalent_radii

        return get_covalent_radii().tolist()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

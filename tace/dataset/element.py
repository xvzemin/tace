################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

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


class TorchElement:
    """Map atomic numbers to contiguous element indices.

    Parameters
    ----------
    zs : iterable of int
        Atomic numbers, sorted before assigning indices.
    device : torch.device or str, optional
        Device of the lookup table.

    Examples
    --------
    >>> elements = TorchElement([8, 1])
    >>> elements.z2idx(torch.tensor([8, 1])).tolist()
    [1, 0]
    """

    def __init__(self, zs: Iterable[int], *, device=None):
        self.zs = sorted(zs)
        self.num_elements = len(self.zs)
        table = [-1] * (max(self.zs) + 1)
        for idx, z in enumerate(self.zs):
            table[z] = idx
        self.lookup_table = torch.tensor(table, dtype=torch.int64, device=device)

    def z2idx(self, z: Tensor) -> Tensor:
        return self.lookup_table.to(z.device)[z]

    def __len__(self) -> int:
        return len(self.zs)


def build_element_lookup(atomic_numbers: Iterable[int]) -> TorchElement:
    """Build an element table from the dataset's atomic numbers."""
    return TorchElement(atomic_numbers)


def __getattr__(name):
    if name == "ATOMIC_COVALENT_RADII":
        from tace.models.physical_prior import get_covalent_radii

        return get_covalent_radii().tolist()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

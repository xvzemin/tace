################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from functools import cache
from pathlib import Path

import yaml

from equivariantx.utils import element_mapping

from .io.base import Release
from .io.mad2_0 import MAD2_0Reader
from .io.matpes import MatPESReader
from .io.mptrj import MPtrjReader
from .io.oc20 import OC20Reader
from .io.oc22 import OC22Reader
from .io.oc25 import OC25Reader
from .io.odac25 import ODAC25Reader
from .io.omat24 import OMat24Reader
from .io.omc25 import OMC25Reader
from .io.omol25 import OMol25Reader
from .io.opoly26 import OPoly26Reader
from .io.pft import PFTReader
from .io.salex import SAlexReader

READERS = {
    reader.name.casefold(): reader
    for reader in (
        OC20Reader,
        OC22Reader,
        OMat24Reader,
        OC25Reader,
        OMol25Reader,
        OPoly26Reader,
        OMC25Reader,
        ODAC25Reader,
        SAlexReader,
        MPtrjReader,
        MatPESReader,
        PFTReader,
        MAD2_0Reader,
    )
}
DATASETS = {reader.release_name or reader.name: reader for reader in READERS.values()}
NAMES = {name.casefold(): name for name in DATASETS}

# Neutral Hund multiplicities (unpaired electrons + 1), indexed by Z.
# These are reference states, not spin labels from an ORCA scan.
# fmt: off
OMOL25_MULTIPLICITY = (
    0,  # unused
    2, 1,  # H–He
    2, 1, 2, 3, 4, 3, 2, 1,  # Li–Ne
    2, 1, 2, 3, 4, 3, 2, 1,  # Na–Ar
    2, 1, 2, 3, 4, 7, 6, 5, 4, 3, 2, 1, 2, 3, 4, 3, 2, 1,  # K–Kr
    2, 1, 2, 3, 6, 7, 6, 5, 4, 1, 2, 1, 2, 3, 4, 3, 2, 1,  # Rb–Xe
    2, 1, 2, 3, 4, 5, 6, 7, 8, 9, 6, 5, 4, 3, 2, 1, 2,  # Cs–Lu
    3, 4, 5, 6, 5, 4, 3, 2, 1, 2, 3, 4,  # Hf–Bi
)
# fmt: on


def isolated_atom_state(head: str, z: int) -> dict[str, float]:
    """Return the electronic inputs specified by the head's neutral reference."""
    if head.casefold() != OMol25Reader.fidelity:
        return {}
    if not 1 <= z < len(OMOL25_MULTIPLICITY):
        raise ValueError(f"No OMol25 reference multiplicity for Z={z}")
    return {"total_charge": 0.0, "total_spin": float(OMOL25_MULTIPLICITY[z])}


@cache
def isolated_atom_energies():
    """Neutral isolated-atom energies in eV, indexed by head and atomic number."""
    with Path(__file__).with_name("isolated_atoms.yaml").open(encoding="utf-8") as f:
        return {
            name.casefold(): element_mapping(values)
            for name, values in yaml.safe_load(f).items()
        }


def dataset_sources(
    dataset, root, *, rattled=False, prefer_local=True
) -> tuple[dict, list[Release]]:
    """Return explicit TACE sources and their files without downloading data."""
    reader = DATASETS.get(NAMES.get(dataset.casefold()))
    if reader is None:
        raise ValueError(f"Unknown dataset: {dataset}")
    dataset = reader(root, rattled=rattled, prefer_local=prefer_local)
    return dataset.sources(), dataset.files

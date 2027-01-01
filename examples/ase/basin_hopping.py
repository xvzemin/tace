################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import torch
from ase.io import read, write
from ase.optimize import FIRE
from ase.optimize.basin import BasinHopping

from tace.interface.ase import TACEAseCalc

# Foundation models are downloaded and cached automatically.
model = "TACE-OAM-L"

dtype = "float32"
device = "cuda" if torch.cuda.is_available() else "cpu"
fidelity_idx = 0  # first fidelity

dispersion = False
filter = "frechet"
atoms = read("../data/liquid-64.xyz")

atoms.calc = TACEAseCalc(
    model=model,
    dtype=dtype,
    device=device,
    fidelity_idx=fidelity_idx,
)

bh = BasinHopping(
    atoms,
    # temperature=0.1,
    dr=0.1,
    optimizer=FIRE,
    fmax=0.05,
)

bh.run(steps=1000)

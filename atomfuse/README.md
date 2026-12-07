# AtomFuse

AtomFuse runs model-specific training and inference with [EquivariantX](../equivariantx/).
It ships with TACE. From the root of the TACE checkout, install all three with:

```bash
python -m pip install .
```

You can inspect a TACE execution plan on CPU. Running it requires an NVIDIA GPU
and a CUDA-enabled PyTorch installation.

## Predict energy and forces

This ASE example uses the released TACE-OAM-7M weights, downloaded on first use.
Displace one atom in a silicon cell to get a nonzero force:

```python
from ase.build import bulk
from atomfuse.targets.ase import optimize_calculator
from tace.interface.ase import TACEAseCalc

atoms = bulk("Si", "diamond", a=5.43)
atoms.positions[1, 0] += 0.05
calc = TACEAseCalc("TACE-OAM-7M", device="cuda", dtype="float32")
atoms.calc = optimize_calculator(calc, family="tace")
print(f"{atoms.get_potential_energy():.3f} eV", atoms.get_forces().shape)
# -10.804 eV (2, 3)
```

[Execution plans and Python API](https://tace.readthedocs.io/en/latest/guide/atomfuse_adapters.html) ·
[LAMMPS ML-IAP](https://tace.readthedocs.io/en/latest/guide/lammps.html)

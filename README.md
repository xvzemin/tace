[![TACE](https://img.shields.io/pypi/v/tace?style=for-the-badge&label=TACE)](https://pypi.org/project/tace/)
[![Docs](https://img.shields.io/readthedocs/tace?style=for-the-badge&label=docs)](https://tace.readthedocs.io/en/latest/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)
<!-- [![Matbench Discovery](https://img.shields.io/badge/Matbench%20Discovery-SOTA-brightgreen?style=for-the-badge)](https://matbench-discovery.materialsproject.org/) -->

# <img src="figures/logo.svg" width="60" alt=""> Tensor Atomic/Edge Cluster Expansion 


TACE is designed with physical priors and strong inductive biases to enhance extrapolation capability. 
It performs Atomic Cluster Expansion and Edge Cluster Expansion based on spherical tensors 
or irreducible Cartesian tensors, with an optional attention architecture.

![TACE and TECE architecture with spherical and Cartesian O(3) and O(2) representations and time reversal](figures/arch.svg)

## Documentation

[Documentation](https://tace.readthedocs.io)

[Installation](docs/source/installation/index.rst)

[Prediction with ASE](docs/source/tutorials/deployment/ase.rst)

[Training and datasets](docs/source/tutorials/training/index.rst)

[Conversion between spherical and Cartesian spaces](docs/source/tutorials/training/conversion.rst)

[Configuration reference](docs/source/tutorials/configuration/index.rst)

## Foundation models

Start with `TACE-OAM-L` for the [ASE example](docs/source/tutorials/deployment/ase.rst).
The [model guide](docs/source/tutorials/foundation.rst) lists the six published
[checkpoints](https://huggingface.co/xvzemin/tace-foundations/tree/main) for
TACE-7M, TACE-L and TECE-RRA.

## Install and train

Use Python 3.12 or 3.13. Linux supports the full workflow. Windows and
Apple silicon macOS support basic PyTorch inference. See the
[installation guide](docs/source/installation/index.rst) for device requirements.

```bash
git clone https://github.com/xvzemin/tace
cd tace
pip install .
python examples/data/download_hae25.py
cd examples/train/TACE
tace-train -cn tace.yaml
```

## Fine-tuning

See [FullFT, FreezeFT, LoRAFT and DoRAFT](docs/source/tutorials/training/fine_tuning.rst).

## Overview

Currently, the officially supported properties include:

- Energy
- Forces (conservative | direct)
- Hessian (energy derivatives for prediction | [direct](docs/source/tutorials/extensions/hip_tace.rst) for training and prediction)
- Stress (conservative | direct)
- Virials (conservative | direct)
- Charges (lagrangian or uniform_distribution)
- Dipole moment (conservative | direct)
- Polarization (conservative, multi-value for PBC systems)
- Polarizability (conservative | direct)
- Born effective charges (conservative, under electric field)
- Atomic stresses (conservative, predict only)
- Atomic virials (conservative, predict only)
- Absolute final collinear magmoms
- Collinear magnetic forces
- Noncollinear magnetic forces

## Plugins

TACE currently supports the following plugins:

- **mTACE**    (Magnetic, with and without Spin-Orbit Coupling)
- **HIP-TACE** (Hessian Interatomic Potential)

## Interfaces

- ✅ Supports integration with [ASE Calculator](https://wiki.fysik.dtu.dk/ase/).

- ✅ Supports integration with [LAMMPS-ML-IAP](https://github.com/lammps/lammps).

- ✅ Supports integration with [TorchSim](https://torchsim.github.io/torch-sim/).

- ✅ Supports integration with [NVIDIA ALCHEMI Toolkit](https://github.com/NVIDIA/nvalchemi-toolkit).

- ✅ Supports integration with [OpenMM-ML](https://github.com/openmm/openmm-ml) (OpenMM-ML -> ASE -> TACE).

## Contact

For bugs or feature requests, please use the
[TACE issue](https://github.com/xvzemin/tace/issues).

<!-- For usage discussions, you can join the TACE community through QQ or Discord.

<table>
  <tr>
    <th>QQ</th>
    <th>Discord</th>
  </tr>
  <tr>
    <td align="center">
      <img src="figures/qq.jpg" alt="TACE QQ QR code" width="260">
    </td>
    <td align="center">
      <img src="figures/discord.jpg" alt="TACE Discord QR code" width="260">
    </td>
  </tr>
</table> -->

## Citing

See the [citation guide](docs/source/tutorials/reference/citation.rst) for the papers to cite.

If you use TACE/TECE, please cite our papers:

```bibtex
@misc{xu2026spectralspatialtensoratomiccluster,
  title={Spectral/Spatial Tensor Atomic Cluster Expansion with Universal Embeddings in Cartesian Space}, 
  author={Zemin Xu and Wenbo Xie and P. Hu},
  year={2026},
  eprint={2509.14961},
  archivePrefix={arXiv},
  primaryClass={stat.ML},
  url={https://arxiv.org/abs/2509.14961}, 
}

@misc{xu2026edgeclusterexpansionradial,
  title={Edge Cluster Expansion with Radial Rotary Attention for Interatomic Potentials}, 
  author={Zemin Xu and Wenbo Xie and P. Hu},
  year={2026},
  eprint={2607.10664},
  archivePrefix={arXiv},
  primaryClass={stat.ML},
  url={https://arxiv.org/abs/2607.10664}, 
}
```

If you use Local O(2) Frame, please cite our papers: 

```bibtex
@misc{xu2026lookingglassefficientparitycompletelearning,
  title={Through the Looking-Glass: Efficient Parity-Complete Learning via Local $O(2)$ Frames}, 
  author={Zemin Xu and Wenbo Xie},
  year={2026},
  eprint={2608.16592},
  archivePrefix={arXiv},
  primaryClass={physics.chem-ph},
  url={https://arxiv.org/abs/2608.16592}, 
}
```

If you use cartnn, Cartesian-3j, cMACE, cNequIP, cAllegro, please cite our papers:

```bibtex
@inproceedings{xu2026a,
  title={A Cartesian-3j Framework for Machine Learning Interatomic Potentials},
  author={Zemin Xu and Chenyu Wu and Wenbo Xie and Peijun Hu},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning},
  series={Proceedings of Machine Learning Research},
  volume={306},
  pages={142308--142323},
  year={2026},
  url={https://proceedings.mlr.press/v306/xu26br.html}
}
```

## Development

Run both test suites from the repository root:

```bash
pip install -e ".[dev,spb,torchsim]"
ruff check .
ruff format --check .
pytest tests -q
pytest equivariantx/tests -q
```

## License

The TACE code is published and distributed under the MIT License.

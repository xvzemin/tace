################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from importlib import import_module

__all__ = [
    "CompileTensorModel",
    "AOTICompiledLammpsModel",
    "AOTICompiledTensorModel",
    "export_aotinductor",
    "export_lammps_aotinductor",
    "load_aotinductor",
    "load_lammps_aotinductor",
]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = ".wrapper" if name == "CompileTensorModel" else ".aot"
    return getattr(import_module(module, __name__), name)

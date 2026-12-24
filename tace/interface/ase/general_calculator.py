################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

from typing import Dict, Optional

from tace.dataset.quantity import SUPPORTED_EMBEDDING_PROPERTIES

from .calculator import TACEAseCalc


class GeneralTACEAseCalc(TACEAseCalc):
    """TACE ASE calculator with additional named embedding inputs.

    Parameters
    ----------
    model : str, pathlib.Path or torch.nn.Module
        Foundation model name, model file, or loaded model.
    keys : dict of str to str, optional
        Mapping from embedding property to an ``Atoms.info`` or ``Atoms.arrays`` key.
    **kwargs
        Arguments to `TACEAseCalc`.
    """

    def __init__(
        self,
        model: str,
        *,
        keys: Optional[Dict[str, str]] = None,
        **kwargs,
    ):
        keys = {} if keys is None else dict(keys)
        for name, atoms_key in keys.items():
            if name not in SUPPORTED_EMBEDDING_PROPERTIES:
                raise ValueError(
                    f"{name!r} is not an embedding property; allowed properties are "
                    f"{SUPPORTED_EMBEDDING_PROPERTIES}"
                )
            if not isinstance(atoms_key, str) or not atoms_key:
                raise ValueError(
                    f"The Atoms key for {name!r} must be a nonempty string"
                )

        super().__init__(model=model, **kwargs)
        self.keys = keys
        self.embedding_property = list(self.embedding_property)
        for name, atoms_key in keys.items():
            if name not in self.embedding_property:
                self.embedding_property.append(name)
            self.keySpecification[name] = atoms_key

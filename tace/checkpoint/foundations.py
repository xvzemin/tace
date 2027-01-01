################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import shutil
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
from huggingface_hub import hf_hub_download

from ..utils.env import CACHE_DIR

FOUNDATION_FILES = {
    "TACE-OMat24-7M": "TACE-OMat24-7M.pt",
    "TACE-OAM-7M": "TACE-OAM-7M.pt",
    "TACE-OMat24-L": "TACE-OMAT24-L.pt",
    "TACE-OAM-L": "TACE-OAM-L.pt",
    "TECE-OMat24-RRA-1.0": "TECE-OMat24-RRA-1.0.pt",
    "TECE-OAM-RRA-1.0": "TECE-OAM-RRA-1.0.pt",
}


class CachedModelRegistry(Mapping):
    """Resolve registered weights on first use, sharing downloads across ranks."""

    def __init__(self, registry: dict[str, str]):
        self._registry = registry

    def __getitem__(self, key: str) -> Path:
        filename = self._registry[key]
        target = CACHE_DIR / filename
        if target.is_file():
            return target

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        with FileLock(str(target) + ".lock"):
            if not target.is_file():
                source = hf_hub_download(
                    repo_id="xvzemin/tace-foundations",
                    filename=filename,
                    revision="main",
                    cache_dir=CACHE_DIR,
                )
                # A concurrent worker must never load a partial checkpoint.
                with TemporaryDirectory(dir=CACHE_DIR) as staging:
                    temp = Path(staging) / filename
                    shutil.copyfile(source, temp)
                    temp.replace(target)
        return target

    def __iter__(self):
        return iter(self._registry)

    def __contains__(self, key):
        return key in self._registry

    def __len__(self):
        return len(self._registry)

    def list_models(self) -> list[str]:
        return sorted(self._registry.keys())

    def print_models(self):
        print("Available pretrained models:")
        for name in self.list_models():
            print(f"  - {name}")


tace_foundations = CachedModelRegistry(FOUNDATION_FILES)


def resolve_model_path(model: str | Path) -> Path:
    """Resolve a model file or download a registered foundation model.

    Parameters
    ----------
    model : str or pathlib.Path
        Model file ending in ``.pt``, ``.ckpt``, or ``.pt2``,
        or an exact name from ``tace_foundations.list_models()``.

    Returns
    -------
    pathlib.Path
        Local model path. Registered models are cached under ``~/.cache/tace``.
    """
    path = Path(model).expanduser()
    if path.suffix.lower() in (".pt", ".ckpt", ".pt2"):
        return path
    if str(model) in tace_foundations:
        return tace_foundations[str(model)]
    raise ValueError(
        f"Unknown model {str(model)!r}. Provide a .pt, .ckpt, or .pt2 file "
        "or a registered foundation model name. Available models: "
        + ", ".join(tace_foundations.list_models())
    )

################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################
"""Shared release paths and reader defaults for published datasets."""

from dataclasses import dataclass
from pathlib import Path

PUBLIC = "https://dl.fbaipublicfiles.com"
OCP = f"{PUBLIC}/opencatalystproject/data"


@dataclass(frozen=True)
class Release:
    """A downloadable file; several logical splits can share a release."""

    path: Path
    url: str
    md5: str | None = None
    sha256: str | None = None


class DatasetReader:
    """Describe one release independently of the model head it trains."""

    name: str
    fidelity: str
    keys = {}
    formats = {".aselmdb": "aselmdb"}
    archives = {}

    def __init__(self, root, *, rattled=False, prefer_local=True):
        self.base = Path(root).expanduser() / self.name / "dataset"
        self.rattled = rattled
        self.prefer_local = prefer_local
        self.files = []

    @classmethod
    def backend(cls, path):
        """Select the decoder for a file or archive member, not its parent tar."""
        name = str(path).lower()
        for suffix, backend in cls.formats.items():
            if name.endswith(suffix):
                return backend
        return None

    @classmethod
    def storage_format(cls, paths):
        """Identify a uniform decoder without opening the input archives."""
        formats = set(cls.formats.values())
        if len(formats) > 1:
            formats = {cls.archives.get(p.name) or cls.backend(p) for p in paths}
        if len(formats) == 1 and None not in formats:
            return formats.pop()
        return cls.name.casefold()

    def release(self, relative, url, md5=None, *, sha256=None):
        path = self.base / relative
        self.files.append(Release(path, url, md5, sha256))
        return path

    def archive(self, directory, url):
        """Keep the remote filename under the local split directory."""
        return str(self.release(f"{directory}/{Path(url).name}", url))

    def source(self, *, fidelity=None, **splits):
        values = {"fidelity": fidelity or self.fidelity, "reader": self.name.casefold()}
        if self.keys:
            values["keys"] = self.keys.copy()
        values.update(splits)
        return values

    def sources(self):
        """Return the named training and validation inputs for this release."""
        raise NotImplementedError

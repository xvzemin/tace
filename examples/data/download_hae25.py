"""Download the HEA25 training structures from Materials Cloud."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

URL = "https://archive.materialscloud.org/api/records/jkaf5-anv04/files/HEA25.extxyz/content"
MD5 = "6c87c09e71a8ba490f7bbca648175ed6"
DATA_DIR = Path.home() / "dataset" / "HEA25"


def verify(path):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError(f"HEA25 checksum mismatch: {path}")


def main():
    target = DATA_DIR / "HEA25.extxyz"
    if target.exists():
        verify(target)
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {URL}", flush=True)
        with TemporaryDirectory(dir=DATA_DIR) as staging:
            path = Path(staging) / target.name
            with urlopen(URL, timeout=120) as response, path.open("wb") as output:
                shutil.copyfileobj(response, output)
            verify(path)
            path.replace(target)
    print(f"HEA25 is available at {target}")


if __name__ == "__main__":
    main()

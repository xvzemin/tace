"""Download all seven MD22 trajectories and write unsplit extended XYZ files."""

import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
from ase import Atoms
from ase.io.extxyz import write_extxyz
from ase.units import kcal, mol

BASE_URL = "https://sgdml.org/secure_proxy.php?file=repo/datasets"
DATA_DIR = Path.home() / "dataset" / "MD22"
TRAJECTORIES = {
    "Ac-Ala3-NHMe": 85109,
    "DHA": 69753,
    "stachyose": 27272,
    "AT-AT": 20001,
    "AT-AT-CG-CG": 10153,
    "buckyball-catcher": 6102,
    "double-walled_nanotube": 5032,
}


def download(name):
    source = DATA_DIR / "raw" / f"md22_{name}.npz"
    if not source.exists():
        print(f"Downloading {source.name}", flush=True)
        temporary = source.with_suffix(".npz.part")
        url = f"{BASE_URL}/{source.name}"
        with urllib.request.urlopen(url, timeout=120) as response:
            with temporary.open("wb") as output:
                shutil.copyfileobj(response, output)
        if not is_zipfile(temporary):
            raise ValueError(f"Incomplete or invalid MD22 download: {url}")
        temporary.replace(source)
    return source, TRAJECTORIES[name]


def convert(source, target, num_frames):
    with np.load(source, allow_pickle=False) as data:
        numbers = data["z"]
        positions = data["R"]
        energies = data["E"].reshape(-1) * (kcal / mol)
        forces = data["F"] * (kcal / mol)

    shape = (num_frames, len(numbers), 3)
    if positions.shape != shape or forces.shape != shape or len(energies) != num_frames:
        raise ValueError(f"Unexpected MD22 array shapes in {source}")

    atoms = Atoms(numbers=numbers, pbc=False)
    temporary = target.with_suffix(".xyz.part")
    with temporary.open("w") as output:
        for xyz, energy, force in zip(positions, energies, forces, strict=True):
            atoms.positions[:] = xyz
            atoms.info["energy"] = float(energy)
            atoms.arrays["forces"] = force
            write_extxyz(output, atoms, write_results=False)
    temporary.replace(target)
    print(f"Wrote {num_frames} frames to {target}", flush=True)


def main():
    (DATA_DIR / "raw").mkdir(parents=True, exist_ok=True)
    xyz = DATA_DIR / "xyz"
    xyz.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for source, num_frames in pool.map(download, TRAJECTORIES):
            target = xyz / f"{source.stem}.xyz"
            if target.exists():
                print(f"Already exists: {target}", flush=True)
            else:
                convert(source, target, num_frames)


if __name__ == "__main__":
    main()

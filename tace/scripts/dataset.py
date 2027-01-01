################################################################################
# Authors: Zemin Xu
# License: MIT, see LICENSE.md
################################################################################

import argparse
import hashlib
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import yaml
from filelock import FileLock
from tqdm import tqdm

from tace.dataset.catalog import (
    DATASETS,
    NAMES,
    dataset_sources,
    isolated_atom_energies,
)


def overview(name, base, entries, files):
    """Group sources by split, keeping full archive paths in the YAML export."""
    heads = dict.fromkeys(entry["fidelity"] for entry in entries.values())
    refs = isolated_atom_energies()
    lines = [
        f"{name}  |  head: {head}  |  isolated energies: {len(refs[head.casefold()])} elements"
        for head in heads
    ]
    lines.append(f"  {base}")
    shared = len(files) == 1 and files[0].path.name.endswith((".tar", ".tar.gz"))
    if shared:
        lines.append(f"  Archive: {files[0].path.relative_to(base)}")
    width = max(10, *map(len, entries))
    for split in ("train", "valid"):
        rows = []
        for source, entry in entries.items():
            if split not in entry:
                continue
            paths = entry[split]
            if isinstance(paths, list):
                label = f"{len(paths)} files"
            elif shared:
                label = f"[{Path(paths).name}]"
            else:
                path = Path(paths).relative_to(base)
                label = str(next((p for p in path.parents if p.suffix == ".tar"), path))
            rows.append(f"  {source:<{width}}  {entry['reader']:<9}  {label}")
        if rows:
            lines.extend(
                ["", f"  {split.title():<{width}}  {'Reader':<9}  Input", *rows]
            )
    return "\n".join(lines)


def verify(path, file):
    for algorithm, expected in (("md5", file.md5), ("sha256", file.sha256)):
        if expected is None:
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, algorithm).hexdigest()
        if digest != expected:
            raise ValueError(
                f"{path}: expected {algorithm.upper()} {expected}, got {digest}"
            )


def download(file):
    """Resume an unfinished file and publish only after the release checks pass."""
    path = file.path
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(path) + ".lock"):
        if path.is_file():
            verify(path, file)
            return
        part = path.with_name(path.name + ".part")
        start = part.stat().st_size if part.exists() else 0
        request = Request(
            file.url, headers={"Range": f"bytes={start}-"} if start else {}
        )
        with urlopen(request, timeout=120) as response:
            if response.status == 206:
                interval, size = response.headers["Content-Range"].split("/")
                total = int(size)
                if interval != f"bytes {start}-{total - 1}":
                    raise ValueError(f"{path}: unexpected byte range {interval}")
            else:
                start = 0
                total = int(response.headers["Content-Length"])
            with (
                part.open("ab" if start else "wb") as output,
                tqdm(
                    total=total,
                    initial=start,
                    desc=path.name,
                    unit="B",
                    unit_scale=True,
                ) as bar,
            ):
                while chunk := response.read(4 * 1024**2):
                    output.write(chunk)
                    bar.update(len(chunk))
        if part.stat().st_size != total:
            raise ValueError(f"Incomplete dataset file: {part}")
        verify(part, file)
        part.replace(path)


def main():
    parser = argparse.ArgumentParser(
        prog="tace-dataset",
        usage="%(prog)s DATASET [DATASET ...] [options]",
        description="Inspect dataset splits, export training YAML or download original files.",
    )
    parser.add_argument(
        "datasets",
        nargs="+",
        metavar="DATASET",
        help=", ".join(DATASETS),
        type=lambda s: NAMES.get(s.casefold(), s),
        choices=DATASETS,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("dataset"),
        help="Data root (default: %(default)s).",
    )
    parser.add_argument(
        "--yaml",
        action="store_true",
        help="Print source and head YAML (default when redirected).",
    )
    parser.add_argument(
        "--rattled", action="store_true", help="Include the OC20++ Rattled split."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--download", action="store_true", help="Download missing files first."
    )
    mode.add_argument(
        "--links", action="store_true", help="Print release URLs and local paths."
    )
    args = parser.parse_intermixed_args()
    if args.links and args.yaml:
        parser.error("choose either --links or --yaml")
    terminal = sys.stdout.isatty()
    summary = terminal and not args.yaml
    sources = {}
    for index, name in enumerate(dict.fromkeys(args.datasets)):
        base = args.root.expanduser() / DATASETS[name].name / "dataset"
        entries, files = dataset_sources(
            name, args.root, rattled=args.rattled, prefer_local=not args.links
        )
        if args.links and any(not file.path.is_relative_to(base) for file in files):
            base = base.parent
        sources.update(entries)
        if summary:
            if index:
                print()
            print(
                f"{name}  |  {base}"
                if args.links
                else overview(name, base, entries, files)
            )
        for file in files:
            if args.links and terminal:
                print(f"\n  {file.path.relative_to(base)}\n  {file.url}")
            elif args.links:
                print(file.url, file.path, sep="\t")
            elif args.download:
                download(file)
    if not args.links and not summary:
        heads = dict.fromkeys(entry["fidelity"] for entry in sources.values())
        config = {
            "dataset": {"sources": sources},
            "model": {
                "config": {
                    "fidelity": [
                        {"name": head, "atomic_numbers": "auto"} for head in heads
                    ]
                }
            },
        }
        print(yaml.safe_dump(config, sort_keys=False), end="")


if __name__ == "__main__":
    main()

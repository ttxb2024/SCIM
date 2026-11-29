"""Verify and extract a numbered SCIM asset archive on Linux or Windows."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path, PurePosixPath


class PartsReader(io.RawIOBase):
    def __init__(self, paths: list[Path]):
        super().__init__()
        self.paths = iter(paths)
        self.current = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self.current is None:
                try:
                    self.current = next(self.paths).open("rb")
                except StopIteration:
                    return 0
            count = self.current.readinto(buffer)
            if count:
                return count
            self.current.close()
            self.current = None

    def close(self):
        if self.current is not None:
            self.current.close()
        super().close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--group", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((args.asset_dir / "ASSET_MANIFEST.json").read_text())
    entries = manifest["groups"][args.group]["parts"]
    paths = []
    for entry in entries:
        name = entry["name"]
        if Path(name).name != name or "\\" in name:
            raise ValueError("Invalid archive part name")
        path = args.asset_dir / name
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Size mismatch: {name}")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")
        paths.append(path)
        print(f"Verified {name}", flush=True)
    count = 0
    with io.BufferedReader(PartsReader(paths), buffer_size=1024 * 1024) as stream:
        with tarfile.open(fileobj=stream, mode="r|gz") as archive:
            for member in archive:
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or "\\" in member.name:
                    raise ValueError("Unsafe archive path")
                if not name.parts or name.parts[0] not in {"data", "features", "results"}:
                    raise ValueError("Archive member outside asset directories")
                if not member.isfile():
                    raise ValueError("Only regular files are allowed")
                destination = root.joinpath(*name.parts)
                if not destination.resolve().is_relative_to(root.resolve()):
                    raise ValueError("Archive member escapes the project")
                destination.parent.mkdir(parents=True, exist_ok=True)
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError("Missing archive member data")
                with source, destination.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                count += 1
    print(f"Extracted {count} files from {args.group}")


if __name__ == "__main__":
    main()

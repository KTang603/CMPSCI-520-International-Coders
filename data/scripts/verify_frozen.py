#!/usr/bin/env python3
"""Verify the frozen sample, predictions, and reference annotations."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    manifest = json.loads((ROOT / "data/frozen_input_checksums.json").read_text())
    for name, expected in manifest.items():
        with (ROOT / name).open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen input checksum mismatch: {name}")
        print(f"Verified {name}")


if __name__ == "__main__":
    main()

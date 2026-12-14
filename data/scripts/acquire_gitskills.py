#!/usr/bin/env python3
"""Fetch the official GitSkills v1.0.0 SQLite file from Zenodo and verify it."""
import argparse
import hashlib
from pathlib import Path
import subprocess

URL = "https://zenodo.org/records/21875637/files/agent_skills_release.db?download=1"
SIZE = 44_388_249_600
MD5 = "b058631fb1926efac6e82a4706646742"
SHA256 = "062d14bdbd00befde4b26451de43745e8d911bfc6f2a0b67b94e16da469b7d09"


def verify(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f"{path} has {path.stat().st_size:,} bytes, expected {SIZE:,}")
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(16 * 1024 * 1024), b""):
            md5.update(block)
            sha.update(block)
    if (md5.hexdigest(), sha.hexdigest()) != (MD5, SHA256):
        raise ValueError(f"Checksum mismatch for {path}")
    print(f"Verified v1.0.0 ({SIZE:,} bytes), MD5 {MD5}, SHA-256 {SHA256}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/agent_skills_release.db"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only or args.output.exists():
        verify(args.output)
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".part")
    if not partial.exists() or partial.stat().st_size < SIZE:
        subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--continue-at", "-",
                        "--output", str(partial), URL], check=True)
    verify(partial)
    partial.rename(args.output)


if __name__ == "__main__":
    main()

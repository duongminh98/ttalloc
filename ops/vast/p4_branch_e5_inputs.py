"""Package and verify the recorded input snapshots used by the official branch-ranker E5."""

from __future__ import annotations

import argparse
import hashlib
import os
import tarfile
from pathlib import Path

from ttalloc.config import load_config
from ttalloc.logging.store import LogStore
from ttalloc.policies.branch_priority import load_branch_ranker
from ttalloc.sim.load import log_snapshot

BUNDLE = Path("data/p4_branch_e5/inputs.tar.gz")
SNAPSHOTS = {
    "test_main": "33c5669b11bbcfa59eddea50bbc2d69c6a13811189d1fad20cac933032b05e98",
    "val": "75baa209f3fbb198f7c5652741fdcb3a5b0b90a90d3043f55ab14b479ea72afa",
}


def input_files() -> set[Path]:
    cfg = load_config("configs/experiments/e5_branch_priority.yaml")
    params = next(m.params for m in cfg.methods if m.rho_provider == "branch_priority")
    directory = Path(params["branch_model_dir"])
    calibration = Path(params["branch_calibration"])
    checksums = tuple(sorted(params["branch_sha256"].items()))
    load_branch_ranker(directory, calibration, checksums)
    paths = {calibration, *(directory / name for name, _ in checksums if name != "calibration")}
    for split, expected in SNAPSHOTS.items():
        if log_snapshot("qwen3_1_7b", split) != expected:
            raise ValueError(f"{split}: snapshot differs from E5 input")
        store = LogStore.for_split("qwen3_1_7b", split)
        paths.update((store.meta_path.relative_to(Path.cwd()), store.manifest_path.relative_to(Path.cwd())))
        paths.add(Path("data/questions") / f"{split}.jsonl")
        for part in store.manifest():
            for kind in ("traces", "points"):
                paths.add((store.root / kind / part["file"]).relative_to(Path.cwd()))
    return paths


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "restore"))
    args = parser.parse_args()
    if args.mode == "prepare":
        files = input_files()
        BUNDLE.parent.mkdir(parents=True, exist_ok=True)
        temporary = BUNDLE.with_suffix(".tmp")
        with tarfile.open(temporary, "w:gz", dereference=True) as archive:
            for path in sorted(files):
                archive.add(path, arcname=path.as_posix(), recursive=False)
        temporary.replace(BUNDLE)
        print(f"{len(files)} files, {BUNDLE.stat().st_size} bytes, SHA-256 {sha256(BUNDLE)}")
    else:
        if sha256(BUNDLE) != os.environ["TTALLOC_P4_E5_INPUT_SHA256"]:
            raise ValueError("E5 input bundle SHA-256 mismatch")
        with tarfile.open(BUNDLE, "r:gz") as archive:
            archive.extractall(filter="data")
        print(f"Verified {len(input_files())} E5 input files")


if __name__ == "__main__":
    main()

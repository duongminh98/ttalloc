"""Validate and atomically publish the two P2 log checkpoints."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from ttalloc.cli import hash_order
from ttalloc.config import load_config
from ttalloc.data.splits import read_split
from ttalloc.logging.store import LogStore
from ttalloc.sim.load import expected_log_hash

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/experiments/p1_safe.yaml"


class CheckpointError(ValueError):
    pass


def checkpoint(split: str, *, complete: bool, train_limit: int = 500) -> dict[Path, bytes | Path]:
    cfg = load_config(CONFIG)
    assert cfg.model is not None
    store = LogStore.for_split(cfg.model, split)
    qids = hash_order(read_split(split), split)
    seeds = range(8) if split == "val" else range(4)
    expected = {(q, s) for q in (qids if split == "val" else qids[:train_limit]) for s in seeds}
    pilot = {(q, s) for q in qids[:100] for s in (0, 1)} if split == "val" else set()
    if split == "train" and train_limit > 500:
        pilot = {(q, s) for q in qids[:500] for s in seeds}
    raw = store.manifest_path.read_bytes() if store.manifest_path.is_file() else b""
    # The writer can be appending during a periodic sync. Publish only finished lines.
    manifest = raw[:raw.rfind(b"\n") + 1]
    if complete and manifest != raw:
        raise CheckpointError(f"{split}: incomplete manifest line")
    parts = [json.loads(line) for line in manifest.splitlines()]
    keys = [(q, int(s)) for part in parts for q, s in part["keys"]]
    if len(keys) != len(set(keys)) or not pilot <= set(keys) <= expected:
        raise CheckpointError(f"{split}: checkpoint keys are incomplete or outside the locked scope")
    if complete and set(keys) != expected:
        raise CheckpointError(f"{split}: expected {len(expected)} keys, found {len(keys)}")
    if not keys:
        return {}
    meta = store.meta_path.read_bytes()
    if json.loads(meta)["log_hash"] != expected_log_hash(cfg):
        raise CheckpointError(f"{split}: incompatible checkpoint log_hash")
    files: dict[Path, bytes | Path] = {store.manifest_path: manifest, store.meta_path: meta}
    for part in parts:
        name = f"part-{part['part']:05d}.parquet"
        if part["file"] != name or part["n"] != len(part["keys"]):
            raise CheckpointError(f"{split}: invalid manifest part")
        for kind in ("traces", "points"):
            path = store.root / kind / name
            if not path.is_file() or path in files:
                raise CheckpointError(f"{split}: missing or duplicate part {kind}/{name}")
            files[path] = path
    if complete:
        columns = store.read_traces(columns=["qid", "seed"]).to_pydict()
        traces = list(zip(columns["qid"], columns["seed"], strict=True))
        if len(traces) != len(keys) or set(traces) != expected:
            raise CheckpointError(f"{split}: trace keys disagree with the manifest")
        path = store.root / "validate.json"
        report_bytes = path.read_bytes()
        report = json.loads(report_bytes)
        if report["n_chains"] != len(expected) or "schema_error" in report:
            raise CheckpointError(f"{split}: validation report is incomplete or has a schema error")
        if train_limit > 500 and report["pass_rate"] < 0.95:
            raise CheckpointError(f"{split}: validation pass rate below 95%")
        files[path] = report_bytes
        print(f"P2 validation {split}: {report['pass_rate']:.1%}", flush=True)
    print(f"P2 checkpoint {split}: {len(keys)}/{len(expected)}", flush=True)
    return files


def matches(data: bytes | Path, remote: object) -> bool:
    if remote is None:
        return False
    content = data if isinstance(data, bytes) else data.read_bytes()
    lfs = getattr(remote, "lfs", None)
    if lfs is not None:
        return hashlib.sha256(content).hexdigest() == lfs.sha256
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == getattr(remote, "blob_id", None)


def publish(files: dict[Path, bytes | Path], *, verify: bool) -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = os.environ["TTALLOC_HF_REPO"]
    paths = {p.relative_to(ROOT).as_posix(): data for p, data in files.items()}

    def remote_files(revision: str) -> dict[str, object]:
        return {entry.path: entry for entry in api.list_repo_tree(
            repo, "data/logs/qwen3_1_7b", repo_type="dataset", revision=revision, recursive=True,
        )}

    for attempt in range(3):
        info = api.dataset_info(repo)
        if not info.private:
            raise CheckpointError("P2 checkpoints require a private dataset")
        revision = info.sha
        remote = remote_files(revision)
        changes = {p: data for p, data in paths.items() if not matches(data, remote.get(p))}
        for p, data in changes.items():
            if not p.endswith("/manifest.jsonl") or p not in remote:
                continue
            saved = hf_hub_download(repo, p, repo_type="dataset", revision=revision, token=api.token)
            if not isinstance(data, bytes) or not data.startswith(Path(saved).read_bytes()):
                raise CheckpointError("refusing to replace newer or divergent P2 checkpoint")
        if not changes:
            break
        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=data) for p, data in changes.items()]
        try:
            result = api.create_commit(repo, ops, repo_type="dataset", parent_commit=revision,
                                       commit_message="Sync P2 log checkpoint")
            revision = result.oid
            break
        except HfHubHTTPError as exc:
            if attempt == 2 or exc.response is None or exc.response.status_code not in (409, 412):
                raise
    if verify:
        remote = remote_files(revision)
        if any(not matches(data, remote.get(p)) for p, data in paths.items()):
            raise CheckpointError("P2 checkpoint verification failed on Hugging Face")
        print(f"Verified P2 checkpoint on Hugging Face at {revision}", flush=True)


def main() -> int:
    mode = sys.argv[1]
    if mode not in {"restore-check", "sync", "finalize"}:
        raise CheckpointError("invalid P2 checkpoint mode")
    extending = os.environ.get("TTALLOC_JOB") == "p2_extend_train"
    files = checkpoint("val", complete=mode == "finalize" or extending)
    files.update(checkpoint("train", complete=mode == "finalize", train_limit=1000 if extending else 500))
    if mode != "restore-check":
        publish(files, verify=mode == "finalize")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CheckpointError as exc:
        print(f"P2 checkpoint: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
    except Exception as exc:
        print(f"P2 checkpoint: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None

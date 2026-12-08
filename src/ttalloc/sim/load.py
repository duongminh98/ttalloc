"""Nạp môi trường mô phỏng từ config: dữ liệu ghi, câu hỏi, bộ ước lượng và bảng tính sẵn theo mã băm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from ttalloc.config import ExperimentCfg, load_model_cfg
from ttalloc.context import DATA_DIR, load_split_questions, log_hash
from ttalloc.data.prompts import load_prompts
from ttalloc.estimator.train import Estimator
from ttalloc.features.extract import feature_names
from ttalloc.logging.store import LogStore
from ttalloc.sim.env import SimEnv
from ttalloc.sim.logged_source import load_logged
from ttalloc.sim.table import build_table, canonical_paths, table_hash, table_path

ESTIMATORS_DIR = DATA_DIR / "estimators"


def log_snapshot(model: str, split: str) -> str:
    store = LogStore.for_split(model, split)
    manifest = store.manifest_path.read_bytes()
    digest = hashlib.sha256(manifest)
    paths = [store.meta_path]
    for line in manifest.splitlines():
        entry = json.loads(line)
        paths.extend(store.root / kind / entry["file"] for kind in ("traces", "points"))
    for path in paths:
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def expected_log_hash(cfg: ExperimentCfg) -> str:
    if not cfg.model:
        raise ValueError("config thiếu `model`")
    return log_hash(cfg, load_model_cfg(cfg.model), load_prompts(cfg.probe.prompt))


def estimator_identity(cfg: ExperimentCfg, train_log_hash: str) -> dict[str, str]:
    if not cfg.model or cfg.train_split != "train":
        raise ValueError("the estimator requires a model and train_split=train")
    return {"log_hash": train_log_hash, "train_snapshot": log_snapshot(cfg.model, cfg.train_split)}


def estimator_hash(cfg: ExperimentCfg, train_log_hash: str) -> str:
    blob = json.dumps(
        {
            "estimator": cfg.estimator.model_dump(),
            "features": cfg.features.model_dump(),
            "dp": cfg.dp.model_dump(),
            "train": cfg.train_split,
            **estimator_identity(cfg, train_log_hash),
        },
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def estimator_dir(cfg: ExperimentCfg, train_log_hash: str) -> Path:
    if cfg.estimator_path:
        return Path(cfg.estimator_path)
    assert cfg.model
    return ESTIMATORS_DIR / cfg.model / estimator_hash(cfg, train_log_hash)


def load_estimator(cfg: ExperimentCfg, log_hash_value: str) -> tuple[Path, Estimator]:
    path = estimator_dir(cfg, log_hash_value)
    meta_path = path / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"chưa có bộ ước lượng ở {path}; chạy `ttalloc estimator train --exp ...` trước")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = {
        **estimator_identity(cfg, log_hash_value),
        "train_split": cfg.train_split,
        "dp": cfg.dp.model_dump(),
        "features_cfg": cfg.features.model_dump(),
        "features": feature_names(cfg.features.drop_groups),
        "hs": [0, *cfg.estimator.h_train],
        "kind": cfg.estimator.kind,
        "cfg": cfg.estimator.model_dump(),
    }
    if any(meta.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{path}: bộ ước lượng không khớp dữ liệu huấn luyện hoặc cấu hình (I9)")
    return path, Estimator.load(path)


def estimator_artifact(path: Path, kind: str) -> str:
    digest = hashlib.sha256()
    for name in ("meta.json", "isotonic.pkl", "model.txt" if kind == "lightgbm" else "model.pkl"):
        digest.update(hashlib.sha256((path / name).read_bytes()).digest())
    return digest.hexdigest()


def ref_median_chain_len(cfg: ExperimentCfg) -> float:
    if cfg.ref_split != "val":
        raise ValueError("ref_split phải là val để tính trung vị chain_len")
    assert cfg.model
    t = LogStore.for_split(cfg.model, cfg.ref_split).read_traces(columns=["chain_len"])
    if t.num_rows == 0:
        raise FileNotFoundError(f"chưa có dữ liệu ghi của {cfg.ref_split} để tính trung vị chain_len (b_max)")
    return float(pd.Series(t.column("chain_len").to_numpy()).median())


def needs_estimator(cfg: ExperimentCfg) -> bool:
    return any(m.policy in ("price_adaptive", "price_fixed") and m.rho_provider != "curve" for m in cfg.methods)


def load_env(cfg: ExperimentCfg, split: str, build_missing_table: bool = True) -> SimEnv:
    lh = expected_log_hash(cfg)
    assert cfg.model
    chains, meta = load_logged(cfg.model, split, lh)
    questions = {q.qid: q for q in load_split_questions(split)}
    est = None
    omega = 0.0
    table = None
    paths = None
    if needs_estimator(cfg):
        d, est = load_estimator(cfg, lh)
        omega = float(est.meta.get("omega", 0.0))
        paths = canonical_paths(chains, cfg.dp)
        th = table_hash(cfg.dp, cfg.features, estimator_artifact(d, est.kind), log_snapshot(cfg.model, split))
        tp = table_path(cfg.model, split, th)
        if tp.exists():
            table = pd.read_parquet(tp)
        elif build_missing_table:
            table = build_table(chains, cfg.dp, cfg.features, est, paths)
            tp.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(tp, index=False)
    return SimEnv(
        cfg=cfg,
        split=split,
        chains=chains,
        questions=questions,
        c_ans_max=int(meta["c_ans_max"]),
        c_probe_max=int(meta["c_probe_max"]),
        ref_median=ref_median_chain_len(cfg),
        estimator=est,
        omega=omega,
        table=table,
        paths=paths,
    )

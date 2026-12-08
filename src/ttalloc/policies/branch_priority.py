"""DEER stopping with a frozen continuation ranker for shared-budget shortages."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ttalloc.estimator.train import Estimator
from ttalloc.policies.deer import DeerPolicy
from ttalloc.types import Decision, PoolView, QuestionState, TraceKey


@dataclass(frozen=True)
class BranchRanker:
    right: Estimator
    rescue: Estimator
    harm: Estimator
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray

    def score(self, features: pd.DataFrame) -> np.ndarray:
        right = self.right.predict(features, [0])[:, 0]
        rescue = self.rescue.predict(features, [0])[:, 0]
        harm = self.harm.predict(features, [0])[:, 0]
        corrected = np.column_stack(
            (right, rescue, harm, np.log1p(features.b), features.conf_cur, features.consistency, features.n_changes)
        )
        adjustment = ((corrected - self.mean) / self.scale) @ self.coef
        gain = (1 - right) * rescue - right * harm + adjustment * features.requested.eq(1024).to_numpy()
        return np.asarray(gain / features.requested.to_numpy(), dtype=float)


@lru_cache(maxsize=4)
def load_branch_ranker(model_dir: Path, calibration: Path, digests: tuple[tuple[str, str], ...]) -> BranchRanker:
    files = {"calibration"} | {
        f"{model}/{name}"
        for model in ("right", "rescue", "harm")
        for name in ("meta.json", "model.txt", "isotonic.pkl")
    }
    if {name for name, _ in digests} != files:
        raise ValueError("branch ranker requires checksums for all model and calibration files")
    for name, expected in digests:
        path = calibration if name == "calibration" else model_dir / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"branch ranker checksum mismatch: {path}")
    data = json.loads(calibration.read_text(encoding="utf-8"))
    right, rescue, harm = (Estimator.load(model_dir / name) for name in ("right", "rescue", "harm"))
    return BranchRanker(
        right,
        rescue,
        harm,
        np.asarray(data["scaler_mean"]),
        np.asarray(data["scaler_scale"]),
        np.asarray(data["coefficients"]["six_rollouts"]),
    )


@dataclass
class BranchPriorityDeer(DeerPolicy):
    ranker: BranchRanker | None = None
    hard_cap: int = 0
    ranking_calls: int = 0
    ranking_questions: int = 0
    ranking_seconds: float = 0.0

    def decide(self, active: list[QuestionState], pool: PoolView) -> dict[TraceKey, Decision]:
        proposals = super().decide(active, pool)
        options = [
            (s, min(proposals[s.key].max_tokens, self.hard_cap - s.gen_end))
            for s in active
            if proposals[s.key].action == "continue"
        ]
        options = [(s, cap) for s, cap in options if cap >= self.min_segment]
        demand = sum(cap + self.c_probe_max for _, cap in options)
        available = pool.available()
        if demand <= available:
            return proposals

        started = time.perf_counter()
        features = []
        for state, cap in options:
            probe = state.features.last
            assert probe is not None
            features.append(
                {
                    **state.features.vector(),
                    "requested": float(cap),
                    "conf_arith": probe.conf_arith,
                    "has_think_end": float(probe.has_think_end),
                    "share": available / len(options),
                    "funded_share": available / demand,
                }
            )
        assert self.ranker is not None
        for (state, _), score in zip(options, self.ranker.score(pd.DataFrame(features)), strict=True):
            state.rho = float(score)
        self.ranking_calls += 1
        self.ranking_questions += len(options)
        self.ranking_seconds += time.perf_counter() - started
        return proposals

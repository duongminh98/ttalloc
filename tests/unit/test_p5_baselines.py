from __future__ import annotations

import itertools

import numpy as np
import pytest

from sim_helpers import synth_chains, synth_env
from ttalloc.config import BatchCfg, MethodCfg
from ttalloc.estimator.dataset import build_dataset
from ttalloc.estimator.train import train_estimator
from ttalloc.features.extract import feature_names
from ttalloc.policies.branch_priority import BranchRanker
from ttalloc.sim.oracle import run_oracle
from ttalloc.sim.tune import calibrate_m1, spend_ratio
from ttalloc.types import QuestionState


def test_b0_uniform_caps() -> None:
    env = synth_env()
    keys = list(env.chains)[:6]
    for method in (
        MethodCfg(id="B0", policy="uniform"),
        MethodCfg(id="B1", policy="deer", params={"lambda": 0.999, "cap": "per_question_uniform"}),
    ):
        result = env.run(method, keys, 18000)
        assert all(outcome.costs.total <= 3000 for outcome in result.outcomes)
        if method.id == "B0":
            assert all(outcome.n_probes == 0 for outcome in result.outcomes)


def test_m1_fixed_price_calibrated(monkeypatch: pytest.MonkeyPatch) -> None:
    env = synth_env()
    method = MethodCfg(id="M1", policy="price_fixed", params={"mu_min": 0.0, "b_max_mult": None})

    class FixedRho:
        def fill(self, states: list[QuestionState]) -> None:
            for state in states:
                state.rho, state.hstar = 1e-4, 512

    monkeypatch.setattr(env, "provider", lambda _method, _cap: FixedRho())
    draws = env.draws(BatchCfg(composition="all"), 0.5, 4)
    calibration = calibrate_m1(env, method, draws)
    assert 0.98 <= calibration.spend_ratio <= 1.0
    assert calibration.spend_ratio == spend_ratio(env, method, draws, calibration.allowance)
    assert calibration.allowance > 1e-9
    assert not calibration.budget_underused


def test_oracle_matches_bruteforce() -> None:
    rng = np.random.default_rng(2026)
    chains = list(synth_chains(8, [0], seed=32).values())
    for _ in range(12):
        chosen = [chains[i] for i in rng.choice(len(chains), size=3, replace=False)]
        options = []
        for chain in chosen:
            assert chain.gen_end[0] == 0
            points = [(int(chain.gen_end[i]) + chain.answer_cost(i), bool(chain.ans_correct[i]))
                      for i in range(chain.n_points)]
            if chain.natural_end:
                points.append((chain.chain_len + chain.nat_cost(), bool(chain.nat_correct)))
            options.append(points)
        minimum = sum(min(cost for cost, _ in group) for group in options)
        budget = minimum + int(rng.integers(0, 12000))
        optimal = max(
            sum(ok for _, ok in combination)
            for combination in itertools.product(*options)
            if sum(cost for cost, _ in combination) <= budget
        )
        result = run_oracle(chosen, budget)
        assert sum(o.correct for o in result.outcomes) == optimal
        assert result.spent.total <= budget


def test_oracle_is_upper_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    env = synth_env()
    keys = list(env.chains)[:8]
    cfg = env.cfg
    data = build_dataset(env.chains, cfg.dp, cfg.features, cfg.estimator.h_train)
    estimator, _ = train_estimator(data, feature_names(), cfg.estimator)
    env.estimator = estimator
    ranker = BranchRanker(estimator, estimator, estimator, np.zeros(7), np.ones(7), np.zeros(7))
    monkeypatch.setattr("ttalloc.policies.branch_priority.load_branch_ranker", lambda *_: ranker)
    methods = [
        MethodCfg(id="B0", policy="uniform"),
        MethodCfg(id="B1", policy="deer", params={"cap": "per_question_uniform"}),
        MethodCfg(id="B2", policy="deer"),
        MethodCfg(id="branch_six", policy="deer", rho_provider="branch_priority", params={
            "branch_model_dir": ".", "branch_calibration": ".", "branch_sha256": {},
        }),
        MethodCfg(id="M2", policy="price_adaptive", params={"mu_min": 0.0}),
        MethodCfg(id="M3", policy="price_adaptive", rho_provider="curve", params={"mu_min": 0.0}),
        MethodCfg(id="M1", policy="price_fixed", params={"mu_min": 0.0}),
    ]
    for budget in (10000, 16000, 24000):
        upper = run_oracle([env.chains[key] for key in keys], budget)
        for method in methods:
            result = env.run(method, keys, budget, allowance=1e-7 if method.id == "M1" else None)
            assert upper.accuracy >= result.accuracy

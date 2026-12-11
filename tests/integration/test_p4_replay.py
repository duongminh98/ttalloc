"""P4.T2: kiểm thử phát lại. Cùng một thế giới theo kịch bản được ghi bằng logger rồi chạy bằng LoggedSource, và chạy
trực tiếp bằng LiveSource; với log.m = dp.m, log.l_max = dp.l_max và quỹ rộng, hai môi trường phải cho cùng kết quả.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scripted_world import make_world
from ttalloc.config import load_model_cfg
from ttalloc.controller.runner import BatchResult, RunnerCfg, run_batch
from ttalloc.features.events import chains_from_tables
from ttalloc.logging.logger import run_logger
from ttalloc.logging.store import LogStore
from ttalloc.policies.branch_priority import BranchPriorityDeer
from ttalloc.policies.deer import DeerPolicy
from ttalloc.policies.price import PricePolicy
from ttalloc.sim.logged_source import LoggedSource
from ttalloc.types import QuestionState, TraceKey


class FeatureRho:
    """RhoProvider tất định chỉ dựa vào đặc trưng: lệch đặc trưng giữa hai môi trường sẽ làm lệch quyết định."""

    def fill(self, states: list[QuestionState]) -> None:
        for s in states:
            v = s.features.vector()
            conf = v["conf_cur"]
            s.rho = 1e-3 if conf != conf else (1.0 - conf) * 1e-3 - 2e-4 * v["consistency"]
            s.hstar = 64


@pytest.fixture(scope="module")
def world(qwen3_tokenizer: Any) -> Any:
    return make_world(qwen3_tokenizer, n_questions=6, seed=4, max_len_q=None)


@pytest.fixture(scope="module")
def logged(world: Any, tmp_path_factory: pytest.TempPathFactory) -> dict[TraceKey, Any]:
    store = LogStore(tmp_path_factory.mktemp("logs") / "qwen3_1_7b" / "val")
    store.init("LH", {})
    keys = [TraceKey(q, 0) for q in world.questions]
    gold = {q: v.gold for q, v in world.questions.items()}
    run_logger(world.source(), keys, store, world.cfg, "qwen3_1_7b", "val", "LH", gold)
    return chains_from_tables(store.read_traces(), store.read_points())


class ScriptedBranchRanker:
    def score(self, features: pd.DataFrame) -> np.ndarray:
        return 1.0 - features.conf_cur.fillna(0.0).to_numpy()


def _policies(world: Any, c_ans: int, c_probe: int, b_max: int) -> dict[str, Any]:
    mc = load_model_cfg("qwen3_1_7b")
    cfg = world.cfg
    deer = DeerPolicy(
        0.9, mc.deer_conf_mode, mc.deer_require_think_end_after_probe, cfg.dp,
        c_ans, c_probe, cfg.guard.min_segment,
    )
    return {
        "B2": (deer, None),
        "M2": (PricePolicy(cfg.dp, mu_min=0.0, b_max=b_max, run_seed=0), FeatureRho()),
        "branch_six": (BranchPriorityDeer(**vars(deer), ranker=ScriptedBranchRanker(), hard_cap=b_max), None),
    }



def _run(world: Any, src: Any, name: str, budget: int, c_ans: int, c_probe: int) -> BatchResult:
    cfg = world.cfg
    b_max = cfg.log.l_log - c_ans
    pol, prov = _policies(world, c_ans, c_probe, b_max)[name]
    rc = RunnerCfg(b_max, cfg.guard.min_segment, c_ans, c_probe, cfg.dp.b_min, cfg.run_seed, cfg.features.k)
    keys = [TraceKey(q, 0) for q in world.questions]
    return run_batch(keys, pol, src, prov, rc, budget)


def _sig(r: BatchResult) -> list[tuple[Any, ...]]:
    return sorted(
        (o.key.qid, o.correct, tuple(o.costs.as_dict().values()), o.stop_kind, o.n_probes, o.n_rounds)
        for o in r.outcomes
    )


@pytest.mark.parametrize("name", ["B2", "M2", "branch_six"])
def test_replay_sim_equals_live(world: Any, logged: dict[TraceKey, Any], name: str) -> None:
    live_src = world.source()
    c_ans, c_probe = live_src.c_ans_max(), live_src.c_probe_max()
    live = _run(world, live_src, name, 10**6, c_ans, c_probe)
    sim = _run(world, LoggedSource(logged), name, 10**6, c_ans, c_probe)
    assert _sig(live) == _sig(sim)
    assert live.spent.as_dict() == sim.spent.as_dict()


@pytest.mark.parametrize("name", ["B2", "M2", "branch_six"])
def test_replay_small_budget_never_exceeds(world: Any, logged: dict[TraceKey, Any], name: str) -> None:
    live_src = world.source()
    c_ans, c_probe = live_src.c_ans_max(), live_src.c_probe_max()
    n = len(world.questions)
    budget = n * (c_ans + world.cfg.dp.b_min + c_probe) + 300
    for src in (live_src, LoggedSource(logged)):
        r = _run(world, src, name, budget, c_ans, c_probe)
        assert r.spent.total <= budget and len(r.outcomes) == n  # I1, I3 ở cả hai môi trường


def test_logged_world_shape(logged: dict[TraceKey, Any], world: Any, tmp_path: Path) -> None:
    assert len(logged) == len(world.questions)
    assert all(c.natural_end for c in logged.values())


def test_branch_replay_reaches_ranker_under_shortage(world: Any, logged: dict[TraceKey, Any]) -> None:
    source = world.source()
    c_ans, c_probe = source.c_ans_max(), source.c_probe_max()
    cfg = world.cfg
    b_max = cfg.log.l_log - c_ans
    keys = [TraceKey(q, 0) for q in world.questions]
    budget = len(keys) * (c_ans + c_probe + cfg.dp.b_min)
    rc = RunnerCfg(b_max, cfg.guard.min_segment, c_ans, c_probe, cfg.dp.b_min, cfg.run_seed, cfg.features.k)
    measurements = []
    for src in (source, LoggedSource(logged)):
        policy, _ = _policies(world, c_ans, c_probe, b_max)["branch_six"]
        policy.lam = 0.999
        result = run_batch(keys, policy, src, None, rc, budget)
        assert result.spent.total <= budget and len(result.outcomes) == len(keys)
        assert policy.ranking_calls > 0 and policy.ranking_questions > 0 and policy.ranking_seconds > 0
        measurements.append((policy.ranking_calls, policy.ranking_questions))
    assert measurements[0] == measurements[1]


def test_online_resumes_after_completed_seed_pair(
    world: Any, logged: dict[TraceKey, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ttalloc.baseline.checkpoint import read_payload
    from ttalloc.config import MethodCfg
    from ttalloc.context import ModelContext
    from ttalloc.online import run as online
    from ttalloc.sim.env import SimEnv

    cfg = world.cfg.model_copy(update={
        "alphas": [1.0],
        "methods": [MethodCfg(id=name, policy="deer", params={"cap": "none"}) for name in ("first", "second")],
        "online": world.cfg.online.model_copy(update={"seeds": [0, 1]}),
        "sim": world.cfg.sim.model_copy(update={"draws": 3, "max_active": 6, "required_seeds": [0]}),
    })
    live_src = world.source()
    ctx = ModelContext(cfg, live_src.model_cfg, world.tok, world.codec, live_src.prompts)
    env = SimEnv(cfg, "val", logged, world.questions, live_src.c_ans_max(), live_src.c_probe_max(), 100)
    run = tmp_path / "run"
    run.mkdir()
    checkpoint = tmp_path / "seed-checkpoint.json"
    original_batch = online.run_batch
    seen = []

    def interrupted(*args: Any, **kwargs: Any) -> BatchResult:
        seed = args[0][0].seed
        seen.append(seed)
        if seed == 1:
            raise RuntimeError("interrupted")
        return original_batch(*args, **kwargs)

    monkeypatch.setattr(online, "run_batch", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        online.run_online(cfg, ctx, world.generator(), env, world.prompt_ids, run, 6, checkpoint=checkpoint)
    assert seen == [0, 0, 1]
    assert len(read_payload(checkpoint)["seeds"]) == 2
    assert not (run / "summary.json").exists()
    with pytest.raises(ValueError, match="max_active mismatch"):
        online.run_online(cfg, ctx, world.generator(), env, world.prompt_ids, run, 5, checkpoint=checkpoint)

    def resumed(*args: Any, **kwargs: Any) -> BatchResult:
        assert args[0][0].seed == 1
        return original_batch(*args, **kwargs)

    monkeypatch.setattr(online, "run_batch", resumed)
    summary = online.run_online(cfg, ctx, world.generator(), env, world.prompt_ids, run, 6, checkpoint=checkpoint)
    assert [(c["method"], c["seed"]) for c in summary["cells"]] == [
        ("first", 0), ("second", 0), ("first", 1), ("second", 1),
    ]
    pq = pd.read_parquet(run / "per_question.parquet")
    assert len(pq) == 4 * len(world.questions)
    assert not pq.duplicated(["method", "seed", "qid"]).any()


def test_demo_trace_tracks_gpu_source_segments(world: Any) -> None:
    source = world.source()
    cfg = world.cfg
    c_ans, c_probe = source.c_ans_max(), source.c_probe_max()
    b_max = cfg.log.l_log - c_ans
    policy, provider = _policies(world, c_ans, c_probe, b_max)["B2"]
    rc = RunnerCfg(b_max, cfg.guard.min_segment, c_ans, c_probe, cfg.dp.b_min, cfg.run_seed, cfg.features.k)
    keys = [TraceKey(qid, 0) for qid in world.questions]
    trace: list[dict[str, Any]] = []
    result = run_batch(keys, policy, source, provider, rc, 10**6, on_trace=trace.append, trace_text=source.segment_text)

    assert len(trace) == len(result.rounds)
    assert trace[-1]["spent_after"] == result.spent.total
    assert trace[-1]["costs_after"] == result.spent.as_dict()
    assert {item["qid"] for frame in trace for item in frame["completed"]} == set(world.questions)
    generated = [segment for frame in trace for segment in frame["segments"]]
    assert sum(segment["tokens"] for segment in generated) == result.spent.think
    assert any(segment["kind"] == "marker" and segment["text"] for segment in generated)

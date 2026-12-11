"""Chạy thật: Runner + LiveSource trên vLLM + EstimatorRhoProvider (PLAN P4.T1).

Với mỗi cấu hình (alpha, phương pháp, seed), lệnh cũng chạy mô phỏng tương ứng với cùng lô, cùng B, cùng `max_active`
và cùng thứ tự nạp, để cổng G3 dựng dải chấp nhận (A12).
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ttalloc.baseline.checkpoint import read_payload, write_payload
from ttalloc.config import ExperimentCfg, MethodCfg, config_hash
from ttalloc.context import ModelContext
from ttalloc.controller.runner import run_batch
from ttalloc.data.batches import build_batch
from ttalloc.engine.live_source import LiveSource
from ttalloc.logging.schema import COST_FIELDS, PER_QUESTION_SCHEMA, TIMING_SCHEMA, to_table
from ttalloc.logging.store import atomic_write_table
from ttalloc.online.timing import RoundTimer
from ttalloc.policies.branch_priority import BranchPriorityDeer
from ttalloc.runs import gpu_info
from ttalloc.sim.env import Draw, SimEnv, batch_name
from ttalloc.sim.run import needs_calibration, outcome_rows, run_draws, summarize_cell
from ttalloc.sim.tune import calibrate_b2
from ttalloc.types import Generator, TraceKey


def sim_draws_for_batch(env: SimEnv, qids: list[str], budget: int, n: int) -> list[Draw]:
    """Lần rút mô phỏng trên đúng lô của chạy thật: chỉ seed của mỗi câu thay đổi; B giữ nguyên."""
    cf = env.c_full(qids)
    return [Draw(d, env.draw_keys(qids, env.draw_rng(10_000 + d)), budget, cf) for d in range(n)]


def _check_seed(record: dict[str, Any], cell_base: dict[str, Any], seed: int, qids: list[str]) -> None:
    cell, rows, timing = record["cell"], record["rows"], record["timing"]
    if (
        any(cell.get(key) != value for key, value in cell_base.items())
        or cell["seed"] != seed
        or cell["n_questions"] != len(qids)
        or len(rows) != len(qids)
        or {row["qid"] for row in rows} != set(qids)
        or any((row["alpha"], row["method"], row["seed"]) != (cell["alpha"], cell["method"], seed) for row in rows)
        or len(timing) != cell["timing"]["rounds"]
        or sum(row[key] for row in rows for key in COST_FIELDS) != cell["tokens_total"]
        or cell["tokens_total"] > cell["budget"]
        or cell["exceeded"]
    ):
        raise ValueError("incomplete or incompatible online seed checkpoint")


def run_online(
    cfg: ExperimentCfg,
    ctx: ModelContext,
    generator: Generator,
    env: SimEnv,
    prompt_ids: dict[str, list[int]],
    run_dir: Path,
    max_active: int,
    hit_rate: Callable[[], float | None] | None = None,
    log: Callable[[str], None] = print,
    reset_prefix_cache: Callable[[], None] | None = None,
    checkpoint: Path | None = None,
    trace: bool = False,
) -> dict[str, Any]:
    qs = list(env.questions.values())
    qids = build_batch(qs, cfg.batch, np.random.default_rng(cfg.batch.seed))
    bname = batch_name(cfg.batch)
    c_full = env.c_full(qids)
    rows: list[dict[str, Any]] = []
    timing: list[dict[str, Any]] = []
    cells: list[dict[str, Any]] = []
    sim_ref: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    identity = {
        "config": config_hash(cfg), "split": env.split, "qids": qids, "max_active": max_active, "c_full": c_full,
    }
    saved: dict[str, Any] = {}
    if checkpoint is not None and checkpoint.exists():
        payload = read_payload(checkpoint)
        if payload["identity"] != identity:
            raise ValueError("online checkpoint config, batch or max_active mismatch")
        saved = payload["seeds"]
    for alpha in cfg.alphas:
        budget = int(alpha * c_full)
        ref_draws = sim_draws_for_batch(env, qids, budget, cfg.sim.draws)
        references: dict[str, tuple[int | None, dict[str, Any], float]] = {}
        for m in cfg.methods:
            allowance = None
            cell_base: dict[str, Any] = {
                "split": env.split,
                "batch": bname,
                "alpha": alpha,
                "method": m.id,
                "budget": budget,
                "max_active": max_active,
            }
            if needs_calibration(m):
                cal = calibrate_b2(env, m, ref_draws[: cfg.online.calib_draws])
                allowance = cal.allowance
                cell_base |= {
                    "allowance": allowance,
                    "calib_spend_ratio": cal.spend_ratio,
                    "budget_underused": cal.budget_underused,
                }
            # Một tiến trình: run_draws với workers > 1 fork, mà tiến trình này đang giữ engine vLLM (luồng, CUDA);
            # fork lúc đó dễ treo. Kết quả mỗi lần rút không phụ thuộc số tiến trình.
            sim_res = run_draws(env, m, ref_draws, allowance, 1)
            sim_ref += [
                {
                    "alpha": alpha,
                    "method": m.id,
                    "draw": d.draw,
                    "accuracy": r.accuracy,
                    "spent": r.spent.total,
                    "budget": budget,
                }
                for d, r in zip(ref_draws, sim_res, strict=True)
            ]
            references[m.id] = (allowance, cell_base, float(np.mean([r.accuracy for r in sim_res])))
        order: Iterator[tuple[MethodCfg, int]]
        if checkpoint is None:
            order = product(cfg.methods, cfg.online.seeds)
        else:
            order = ((method, seed) for seed, method in product(cfg.online.seeds, cfg.methods))
        for m, seed in order:
            allowance, cell_base, sim_accuracy = references[m.id]
            key = json.dumps([alpha, m.id, seed])
            if key in saved:
                record = saved[key]
                _check_seed(record, cell_base, seed, qids)
                rows.extend(record["rows"])
                timing.extend(record["timing"])
                cells.append(record["cell"])
                log(f"online alpha={alpha} {m.id} seed={seed}: restored from checkpoint")
                continue
            m_live: MethodCfg = m.model_copy(
                update={"rho_provider": "estimator" if m.rho_provider is None else m.rho_provider}
            )
            if reset_prefix_cache is not None:
                reset_prefix_cache()
            keys = [TraceKey(q, seed) for q in qids]
            src = LiveSource(
                generator,
                ctx.codec,
                env.questions,
                prompt_ids,
                cfg,
                ctx.model_cfg,
                ctx.prompts,
                l_log=cfg.log.l_log,
            )
            if (src.c_ans_max(), src.c_probe_max()) != (env.c_ans_max, env.c_probe_max):
                raise ValueError(
                    f"c_ans_max/c_probe_max của chạy thật {(src.c_ans_max(), src.c_probe_max())} "
                    f"khác dữ liệu ghi {(env.c_ans_max, env.c_probe_max)} (I9)"
                )
            pol, prov, b_max = env.make(m_live, allowance)
            rc = dataclasses.replace(env.runner_cfg(b_max), max_active=max_active)
            timer = RoundTimer(hit_rate=hit_rate)
            decision_rounds: list[dict[str, Any]] = []
            t0 = time.time()
            res = run_batch(keys, pol, src, prov, rc, budget, on_round=timer,
                            on_trace=decision_rounds.append if trace else None,
                            trace_text=src.segment_text if trace else None)
            wall = time.time() - t0
            if trace:
                traces.append({"alpha": alpha, "method": m.id, "seed": seed, "rounds": decision_rounds})
            d = Draw(seed, keys, budget, c_full)
            seed_rows = outcome_rows(env, m, alpha, d, res, bname)
            seed_timing = [{**r, "alpha": alpha, "method": m.id, "seed": seed} for r in timer.rows]
            cell = (
                cell_base
                | summarize_cell([res], [d])
                | {
                    "seed": seed,
                    "wall_seconds": round(wall, 1),
                    "timing": timer.totals(),
                    "exceeded": res.spent.total > budget,
                }
            )
            if isinstance(pol, BranchPriorityDeer):
                cell["branch_ranking"] = {
                    "calls": pol.ranking_calls,
                    "questions_ranked": pol.ranking_questions,
                    "seconds": pol.ranking_seconds,
                }
            cell["sim_mean_accuracy"] = sim_accuracy
            if checkpoint is not None:
                cell["gpu"] = gpu_info()
                record = {"cell": cell, "rows": seed_rows, "timing": seed_timing}
                _check_seed(record, cell_base, seed, qids)
                saved[key] = record
                write_payload(checkpoint, {"identity": identity, "seeds": saved})
            rows.extend(seed_rows)
            timing.extend(seed_timing)
            cells.append(cell)
            log(
                f"online alpha={alpha} {m.id} seed={seed}: acc={cell['accuracy']:.4f} "
                f"spend={cell['spend_ratio']:.3f} wall={wall:.0f}s; sim={cell['sim_mean_accuracy']:.4f}"
            )
    atomic_write_table(to_table(rows, PER_QUESTION_SCHEMA), run_dir / "per_question.parquet")
    tt = to_table([{k: r[k] for k in TIMING_SCHEMA.names} for r in timing], TIMING_SCHEMA)
    atomic_write_table(tt, run_dir / "timing.parquet")
    pd.DataFrame(timing).to_parquet(run_dir / "timing_full.parquet", index=False)
    pd.DataFrame(sim_ref).to_parquet(run_dir / "sim_reference.parquet", index=False)
    summary = {
        "name": cfg.name,
        "kind": "online",
        "cells": cells,
        "batch_qids": qids,
        "gpu": None,
        "prefix_cache_reset_between_runs": reset_prefix_cache is not None,
        "known_sim_live_gaps": "PLAN mục 7.6",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if trace:
        (run_dir / "decision_trace.json").write_text(json.dumps(traces, ensure_ascii=False), encoding="utf-8")
    return summary

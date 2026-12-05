"""Sample continuation branches from fixed, previously recorded training prefixes."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ttalloc.cli import _bounds_extra, _live_source, _vllm
from ttalloc.config import load_config
from ttalloc.context import _q_from_json, max_model_len, model_context, prompt_ids_for
from ttalloc.engine.live_source import LiveSource
from ttalloc.sim.load import expected_log_hash
from ttalloc.types import AdvanceRequest, Question, TraceKey

INPUT = Path("data/pairwise_pilot")
OUTPUT = Path("runs/pairwise_pilot")
CONFIG = Path("configs/experiments/qwen3.yaml")


@dataclass(frozen=True)
class Prefix:
    qid: str
    seed: int
    point: int
    pos: int
    ids: tuple[int, ...]


def read_inputs() -> tuple[dict[str, Any], list[Prefix], list[Question]]:
    plan = json.loads((INPUT / "plan.json").read_text())
    if plan["split"] != "train" or plan["continue_caps"] != [512, 1024] or plan["repetitions_per_action"] != 6:
        raise ValueError("pilot expected the approved training-only input plan")
    for file in ("prefixes.parquet", "questions.jsonl"):
        if hashlib.sha256((INPUT / file).read_bytes()).hexdigest() != plan["files"][file]:
            raise ValueError(f"checksum mismatch for {file}")
    prefixes = [
        Prefix(r.qid, r.recorded_seed, r.point_idx, r.answer_pos, tuple(int(i) for i in r.prefix_ids))
        for r in pd.read_parquet(INPUT / "prefixes.parquet").itertuples(index=False)
    ]
    questions = [_q_from_json(json.loads(line)) for line in (INPUT / "questions.jsonl").read_text().splitlines()]
    if len(prefixes) != 64 or {p.qid for p in prefixes} != {q.qid for q in questions} or len(questions) != 64:
        raise ValueError("pilot requires 64 distinct training inputs")
    if any(not 0 < p.pos <= len(p.ids) for p in prefixes):
        raise ValueError("invalid recorded answer position")
    return plan, prefixes, questions


def branch_batch(
    src: LiveSource, prefixes: list[Prefix], cap: int, replicate: int, minimum: int
) -> list[dict[str, Any]]:
    # Same replicate seeds across actions, distinct seeds across replicate numbers.
    keys = [TraceKey(p.qid, 10000 + 6 * p.seed + replicate) for p in prefixes]
    src.start(keys)
    for p, key in zip(prefixes, keys, strict=True):
        chain = src.chains[key]
        chain.chain.extend(p.ids)
        chain.pos = p.pos
        chain.n_points = p.point
        chain.local = None  # no probe features needed in the label-only rollout
    segments = src.advance([AdvanceRequest(k, minimum, cap, True) for k in keys]) if cap else [None] * len(keys)
    tails = [src.chains[k].chain[len(p.ids) :] for p, k in zip(prefixes, keys, strict=True)]
    answers = src.answer(keys)
    out = []
    for p, key, segment, tail, answer in zip(prefixes, keys, segments, tails, answers, strict=True):
        if len(tail) > cap or answer.correct is None:
            raise AssertionError(f"invalid answer or continuation budget for {key}")
        out.append(
            {
                "qid": p.qid,
                "recorded_seed": p.seed,
                "point_idx": p.point,
                "replicate": replicate,
                "sampling_seed": key.seed,
                "cap": cap,
                "think_tokens": len(tail),
                "segment_kind": segment.kind if segment else "immediate",
                "suffix_ids": tail,
                "correct": answer.correct,
                "answer": answer.extracted,
                "answer_prompt_tokens": answer.prompt_tokens,
                "answer_output_tokens": answer.output_tokens,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-input", action="store_true")
    args = parser.parse_args()
    plan, prefixes, questions = read_inputs()
    cfg = load_config(CONFIG)
    if plan["log_hash"] != expected_log_hash(cfg):
        raise ValueError("model, tokenizer revision or prompts differ from recorded prefixes")
    if args.check_input:
        print(f"input checks passed: {len(prefixes)} prefixes")
        return
    ctx = model_context(cfg)
    prompts = prompt_ids_for(questions, ctx)
    src = _live_source(
        ctx,
        _vllm(ctx, max_model_len(prompts, max(len(p.ids) for p in prefixes) + 1024, _bounds_extra(ctx))),
        questions,
        prompts,
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT / "branches.parquet"
    receipt = OUTPUT / "pilot-checkpoint.json"
    signature = hashlib.sha256((INPUT / "plan.json").read_bytes()).hexdigest()
    if receipt.exists() and json.loads(receipt.read_text())["input_plan_sha256"] != signature:
        raise ValueError("pilot output already belongs to a different input selection")
    if output.exists() and not receipt.exists():
        raise ValueError("existing pilot data has no matching input receipt")
    rows = pd.read_parquet(output).to_dict("records") if output.exists() else []

    def checkpoint() -> None:
        tmp = receipt.with_suffix(".tmp")
        tmp.write_text(json.dumps({"input_plan_sha256": signature, "completed_records": len(rows)}) + "\n")
        tmp.replace(receipt)

    checkpoint()
    completed = {(r["qid"], r["cap"], r["replicate"]) for r in rows}
    if len(completed) != len(rows):
        raise ValueError("duplicate records in pilot checkpoint")
    for cap in [0, *plan["continue_caps"]]:
        for replicate in range(plan["repetitions_per_action"]):
            pending = [p for p in prefixes if (p.qid, cap, replicate) not in completed]
            for i in range(0, len(pending), 16):
                rows.extend(branch_batch(src, pending[i : i + 16], cap, replicate, cfg.dp.m))
                tmp = output.with_suffix(".tmp")
                pd.DataFrame(rows).to_parquet(tmp, index=False)
                tmp.replace(output)
                checkpoint()
            print(f"cap={cap} replicate={replicate + 1} records={len(rows)}", flush=True)
    expected = plan["continue_replays"] + plan["stopping_replays"]
    if len(rows) != expected or sum(r["think_tokens"] for r in rows) > plan["continue_thinking_token_ceiling"]:
        raise AssertionError("pilot output count or token ceiling mismatch")
    print(f"pilot complete: {expected} labels", flush=True)


if __name__ == "__main__":
    main()

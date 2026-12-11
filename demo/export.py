"""Xuất dữ liệu phát lại đã ẩn ID câu hỏi từ một thư mục ttalloc online."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

METHODS = ("B2", "branch_six")
STAGES = ("t_advance", "t_probe", "t_answer", "t_controller")


def export(run: Path, question_file: Path | None = None) -> dict[str, Any]:
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    if summary["kind"] != "online" or not summary["gpu"]:
        raise ValueError("Cần thư mục kết quả chạy thật có thông tin GPU")
    timing = pd.read_parquet(run / "timing_full.parquet")
    questions = pd.read_parquet(run / "per_question.parquet")
    alphas = set(questions.alpha)
    if len(alphas) != 1 or set(questions.method) != set(METHODS):
        raise ValueError("Cần một mức quỹ và đúng hai phương pháp")
    trace_file = run / "decision_trace.json"
    traces = (
        {(item["method"], item["seed"]): item["rounds"] for item in json.loads(trace_file.read_text())}
        if trace_file.exists() else {}
    )
    qids = {qid: f"Câu {i}" for i, qid in enumerate(summary["batch_qids"], 1)}
    seeds = []
    for seed, cells in questions.groupby("seed"):
        paired = cells.pivot(index="qid", columns="method", values="correct")
        if paired.isna().any().any() or set(paired.index) != set(qids):
            raise ValueError(f"Seed {seed} thiếu kết quả ghép cặp")
        runs = []
        for method in METHODS:
            cell, = (c for c in summary["cells"] if c["method"] == method and c["seed"] == seed)
            part = timing[(timing.seed == seed) & (timing.method == method)].sort_values("round")
            events = traces.get((method, seed))
            if part["round"].tolist() != list(range(len(part))) or (events is not None and len(events) != len(part)):
                raise ValueError(f"Thiếu vòng cho {method}, seed {seed}")
            rounds = []
            for i, row in enumerate(part.itertuples(index=False)):
                frame: dict[str, Any] = {
                    "seconds": [round(float(getattr(row, key)), 3) for key in STAGES],
                    "active": row.n_active,
                }
                if events is not None:
                    event = events[i]
                    if event["round"] != i:
                        raise ValueError("Log quyết định lệch thứ tự vòng")
                    frame["availableBefore"] = event["available_before"]
                    frame["reservedBefore"] = event["reserved_before"]
                    frame["spentAfter"] = event["spent_after"]
                    frame["costsAfter"] = event["costs_after"]
                    frame["decisions"] = [{**d, "qid": qids[d["qid"]]} for d in event["decisions"]]
                    frame["segments"] = [{**s, "qid": qids[s["qid"]]} for s in event["segments"]]
                    frame["completed"] = [{**c, "qid": qids[c["qid"]]} for c in event["completed"]]
                rounds.append(frame)
            runs.append({
                "method": method, "correct": int(paired[method].sum()), "budget": int(cell["budget"]),
                "spent": int(cell["tokens_total"]), "wall": cell["wall_seconds"], "rounds": rounds,
            })
        if runs[0]["budget"] != runs[1]["budget"]:
            raise ValueError("Hai phương pháp dùng quỹ khác nhau")
        seeds.append({
            "seed": int(seed), "runs": runs,
            "onlyDeer": int((paired.B2 & ~paired.branch_six).sum()),
            "onlyRanker": int((~paired.B2 & paired.branch_six).sum()),
        })
    payload = {
        "schema": 1, "source": run.name, "gpu": summary["gpu"][0].split(",")[0],
        "alpha": alphas.pop(), "questions": len(qids), "seeds": seeds,
    }
    if question_file is not None:
        problems = {}
        with question_file.open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["qid"] in qids:
                    problem = item["problem"]
                    if item.get("options"):
                        options = "\n".join(f"{chr(65 + i)}. {text}" for i, text in enumerate(item["options"]))
                        problem = f"{problem}\n\n{options}"
                    problems[qids[item["qid"]]] = problem
        if set(problems) != set(qids.values()):
            raise ValueError("Tệp đề bài không có đủ các câu trong log")
        payload["questionText"] = problems
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--questions", type=Path, help="Tệp JSONL chứa đề bài của lô đã chạy.")
    args = parser.parse_args()
    data = json.dumps(export(args.run, args.questions), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    if args.out.suffix == ".js":
        data = f"globalThis.defaultReplay = {data};"
    args.out.write_text(data + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

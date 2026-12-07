source ops/vast/jobs/common.sh
need_approval

step "log test_clean x8"
# Keep the in-memory portion small so a rental deadline leaves fewer finished traces unsaved.
ttalloc log --exp "$EXP" --split test_clean --seeds 0-7 --set log.flush_every=16
step "validate-logs test_clean"
ttalloc validate-logs --exp "$EXP" --split test_clean
python3 - <<'PYTHON'
import json

from ttalloc.data.splits import read_split
from ttalloc.logging.store import LogStore
from ttalloc.types import TraceKey

store = LogStore.for_split("qwen3_1_7b", "test_clean")
expected = {TraceKey(qid, seed) for qid in read_split("test_clean") for seed in range(8)}
report = json.loads((store.root / "validate.json").read_text(encoding="utf-8"))
if store.completed_keys() != expected or report["n_chains"] != len(expected) or not report["ok"]:
    raise SystemExit("test_clean: bộ khóa hoặc kết quả kiểm tra chuỗi không đạt")
PYTHON

step "sync verified test_clean"
python3 ops/hf_sync.py push data/logs/qwen3_1_7b/test_clean data/questions/test_clean.jsonl

# Run the frozen P5 ranker pilot, then the approved E5 test and G3 on the same GPU.
source ops/vast/jobs/common.sh
need_approval
step "verify pinned E5 inputs"
python3 ops/vast/p4_branch_e5_inputs.py restore
step "P4 branch ranker validation pilot at 40%"
ttalloc online run --exp configs/experiments/p4_branch_val_pilot.yaml
step "verify live validation pilot"
python3 - <<'PYTHON'
import json
from pathlib import Path

run, = Path("runs").glob("*_online-p4_branch_val_pilot_*")
cells = json.loads((run / "summary.json").read_text(encoding="utf-8"))["cells"]
if len(cells) != 2 or any(cell["exceeded"] or cell["n_questions"] != 64 for cell in cells):
    raise SystemExit("Pilot failed the budget or coverage check")
ranker, = (cell for cell in cells if cell["method"] == "branch_six")
if ranker["branch_ranking"]["calls"] < 1:
    raise SystemExit("Validation pilot did not exercise the ranker")
PYTHON
step "eval-test E5 MATH-500 at 50%"
ttalloc eval-test --exp configs/locked/e5_online_branch_priority.yaml --approved-by "$TTALLOC_APPROVED_BY"
step "gate G3 from E5"
e5_runs=(runs/*_eval-test-e5_online_branch_priority_*)
if [ "${#e5_runs[@]}" -ne 1 ] || [ ! -f "${e5_runs[0]}/summary.json" ]; then
    echo "Expected one completed E5 run" >&2
    exit 1
fi
ttalloc gate g3 --runs "${e5_runs[0]}"
step "sync E5 and G3 results"
cp docs/test-log.md "${e5_runs[0]}/test-log.md"
python3 ops/hf_sync.py push runs

# Run or resume the approved E5 test after the standalone validation pilot.
source ops/vast/jobs/common.sh
need_approval
step "verify pinned E5 inputs"
python3 ops/vast/p4_branch_e5_inputs.py restore
checkpoint_dir=runs/p4-branch-e5-checkpoints
step "restore completed E5 seeds"
python3 ops/hf_sync.py pull "$checkpoint_dir"
step "eval-test E5 MATH-500 at 50%"
ttalloc eval-test --exp configs/locked/e5_online_branch_priority.yaml --approved-by "$TTALLOC_APPROVED_BY" \
  --checkpoint "$checkpoint_dir/seed-checkpoint.json"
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

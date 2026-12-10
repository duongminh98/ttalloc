# Run or resume the approved E5 test after the standalone validation pilot.
source ops/vast/jobs/common.sh
need_approval
case "${TTALLOC_P4_E5_QUOTA:-50}" in
  50)
    experiment=e5_online_branch_priority
    checkpoint_dir=runs/p4-branch-e5-checkpoints
    ;;
  40)
    experiment=e5_online_branch_priority_40
    checkpoint_dir=runs/p4-branch-e5-40-checkpoints
    ;;
  *)
    echo "Unsupported E5 quota" >&2
    exit 2
    ;;
esac
step "verify pinned E5 inputs"
python3 ops/vast/p4_branch_e5_inputs.py restore
step "restore completed E5 seeds"
python3 ops/hf_sync.py pull "$checkpoint_dir"
step "eval-test E5 MATH-500 at ${TTALLOC_P4_E5_QUOTA:-50}%"
ttalloc eval-test --exp "configs/locked/$experiment.yaml" --approved-by "$TTALLOC_APPROVED_BY" \
  --checkpoint "$checkpoint_dir/seed-checkpoint.json"
step "gate G3 from E5"
e5_runs=(runs/*_eval-test-"${experiment}"_*/summary.json)
if [ "${#e5_runs[@]}" -ne 1 ] || [ ! -f "${e5_runs[0]}" ]; then
    echo "Expected one completed E5 run" >&2
    exit 1
fi
run_dir=${e5_runs[0]%/summary.json}
ttalloc gate g3 --runs "$run_dir"
step "sync E5 and G3 results"
cp docs/test-log.md "$run_dir/test-log.md"
python3 ops/hf_sync.py push runs

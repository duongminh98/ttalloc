# Pilot for the frozen six-rollout ranker on validation questions.
source ops/vast/jobs/common.sh
if [ "${TTALLOC_P4_DEMO_TRACE:-0}" = 1 ]; then
    step "record GPU demo replay at 40%"
    ttalloc online run --exp configs/experiments/demo_gpu_replay.yaml --trace
    replay_runs=(runs/*_online-demo_gpu_replay_*/decision_trace.json)
    if [ "${#replay_runs[@]}" -ne 1 ] || [ ! -f "${replay_runs[0]}" ]; then
        echo "Expected one completed GPU demo trace" >&2
        exit 1
    fi
    run_dir=${replay_runs[0]%/decision_trace.json}
    python3 demo/export.py "$run_dir" "$run_dir/demo-replay.json"
    python3 ops/hf_sync.py push "$run_dir"
    exit 0
fi
step "P4 branch ranker validation pilot at 40%"
ttalloc online run --exp configs/experiments/p4_branch_val_pilot.yaml
step "sync P4 validation measurements"
python3 ops/hf_sync.py push runs

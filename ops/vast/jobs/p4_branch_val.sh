# Pilot for the frozen six-rollout ranker on validation questions.
source ops/vast/jobs/common.sh
step "P4 branch ranker validation pilot at 40%"
ttalloc online run --exp configs/experiments/p4_branch_val_pilot.yaml
step "sync P4 validation measurements"
python3 ops/hf_sync.py push runs

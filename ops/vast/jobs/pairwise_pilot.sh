# Training-only repeated continuation labels for the selected fixed prefixes.
source ops/vast/jobs/common.sh
step "pairwise pilot, training prefixes only"
python3 ops/vast/pairwise_pilot.py

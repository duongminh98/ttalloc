# Mở rộng tập train lên 1.000 câu, giữ lại checkpoint của 500 câu đầu.
source ops/vast/jobs/common.sh
EXP=configs/experiments/p1_safe.yaml
step "log train 1000 x4"
ttalloc log --exp "$EXP" --split train --limit 1000 --seeds 0-3
step "validate-logs train"
ttalloc validate-logs --exp "$EXP" --split train

# P2 bước chạy 1: dữ liệu thăm dò. train 500 câu × 4 seed, toàn bộ val × 8 seed; validate-logs.
# Dùng cấu hình vận hành đã đo ở pilot và cùng log_hash với qwen3.yaml.
source ops/vast/jobs/common.sh
EXP=configs/experiments/p1_safe.yaml
step "log val x8"
ttalloc log --exp "$EXP" --split val --seeds 0-7
step "validate-logs val"
ttalloc validate-logs --exp "$EXP" --split val
step "log train 500 x4"
ttalloc log --exp "$EXP" --split train --limit 500 --seeds 0-3
step "validate-logs train"
ttalloc validate-logs --exp "$EXP" --split train

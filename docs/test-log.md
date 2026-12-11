# Sổ dùng tập kiểm tra

Mỗi lần chạy bất kỳ lệnh nào trên `test_*`, hoặc khóa một cấu hình, ghi một dòng (PLAN mục 7.5).

| Ngày | Lệnh | Tập | Mã băm config | Người duyệt | Ghi chú |
|---|---|---|---|---|---|
| 2026-11-17T18:11:54+00:00 | baseline full | test_main | — | D??ng Tu?n Minh | profile=deer_paper datasets=['math500'] n=500 |

| 2026-11-18 | ??i chi?u CPU t? checkpoint: regrade.py, c?/kh?ng timeout | test_main/math500, ??u ra c? | 3c9fbf102c27 (gi? nguy?n) | D??ng Tu?n Minh ? y?u c?u ??i chi?u c?u h?nh/c?ch ch?m | Kh?ng sinh l?i; 435/500 theo m? DEER tr?n answer_text l?u; grade g?c 441/500; ADR-022 |
| 2026-12-04T12:13:35+00:00 | lock e2_main_qwen3_1_7b_five_seeds | test_main | 02d359bf88d1 | — | configs/locked/e2_main_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:37+00:00 | lock e4_b_min_1024_qwen3_1_7b_five_seeds | test_main | 5730c18bbce9 | — | configs/locked/e4_b_min_1024_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:38+00:00 | lock e4_b_min_256_qwen3_1_7b_five_seeds | test_main | fd69a1f1fbb0 | — | configs/locked/e4_b_min_256_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:39+00:00 | lock e4_drop_ans_type_qwen3_1_7b_five_seeds | test_main | f895ef1bf21a | — | configs/locked/e4_drop_ans_type_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:40+00:00 | lock e4_drop_consistency_qwen3_1_7b_five_seeds | test_main | fce9fae093cf | — | configs/locked/e4_drop_consistency_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:41+00:00 | lock e4_drop_local_conf_qwen3_1_7b_five_seeds | test_main | 09b58e2c25ea | — | configs/locked/e4_drop_local_conf_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:42+00:00 | lock e4_drop_trend_qwen3_1_7b_five_seeds | test_main | 6848f5d5b6c8 | — | configs/locked/e4_drop_trend_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:43+00:00 | lock e4_k_2_qwen3_1_7b_five_seeds | test_main | 426f8760825a | — | configs/locked/e4_k_2_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:43+00:00 | lock e4_k_8_qwen3_1_7b_five_seeds | test_main | 247e5b93b0ec | — | configs/locked/e4_k_8_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:44+00:00 | lock e4_l_max_2048_qwen3_1_7b_five_seeds | test_main | faffc52d97b6 | — | configs/locked/e4_l_max_2048_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:45+00:00 | lock e4_l_max_512_qwen3_1_7b_five_seeds | test_main | 1525d5b95862 | — | configs/locked/e4_l_max_512_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:46+00:00 | lock e4_logreg_qwen3_1_7b_five_seeds | test_main | 126f845a80d8 | — | configs/locked/e4_logreg_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:47+00:00 | lock e4_m_128_qwen3_1_7b_five_seeds | test_main | 1605641a6392 | — | configs/locked/e4_m_128_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:47+00:00 | lock e4_m_512_qwen3_1_7b_five_seeds | test_main | 6f510a525d60 | — | configs/locked/e4_m_512_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:48+00:00 | lock e4_no_b_max_qwen3_1_7b_five_seeds | test_main | 367b46a2e768 | — | configs/locked/e4_no_b_max_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:49+00:00 | lock e4_no_mu_min_qwen3_1_7b_five_seeds | test_main | 1feb78a64bd9 | — | configs/locked/e4_no_mu_min_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:50+00:00 | lock e4_on_stop_best_probe_qwen3_1_7b_five_seeds | test_main | 32665a842fda | — | configs/locked/e4_on_stop_best_probe_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:51+00:00 | lock e4_on_stop_vote_qwen3_1_7b_five_seeds | test_main | 6d43a2c0ee9c | — | configs/locked/e4_on_stop_vote_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:52+00:00 | lock e4_one_horizon_qwen3_1_7b_five_seeds | test_main | cbebc4e22f17 | — | configs/locked/e4_one_horizon_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:13:53+00:00 | lock e4_uncalibrated_qwen3_1_7b_five_seeds | test_main | fc9ea56daafe | — | configs/locked/e4_uncalibrated_qwen3_1_7b_five_seeds.yaml |
| 2026-12-04T12:19:05+00:00 | eval-test e2_main_qwen3_1_7b_five_seeds | test_main | 02d359bf88d1 | Dương Tuấn Minh | runs/20261204-121415_eval-test-e2_main_qwen3_1_7b_five_seeds_02d359bf88d1 |
| 2026-12-04T12:19:39+00:00 | eval-test e2_main_qwen3_1_7b_five_seeds | test_main | 02d359bf88d1 | Dương Tuấn Minh | runs/20261204-121938_estimator-eval-test_main_02d359bf88d1 |
| 2026-12-04T12:23:38+00:00 | eval-test e4_b_min_1024_qwen3_1_7b_five_seeds | test_main | 5730c18bbce9 | Dương Tuấn Minh | runs/20261204-122224_eval-test-e4_b_min_1024_qwen3_1_7b_five_seeds_5730c18bbce9 |
| 2026-12-04T12:13:36+00:00 | lock e2_main_qwen3_1_7b_five_seeds_train500 | test_main | ec8eb3ad7a1d | — | configs/locked/e2_main_qwen3_1_7b_five_seeds_train500.yaml |
| 2026-12-04T12:21:23+00:00 | eval-test e2_main_qwen3_1_7b_five_seeds_train500 | test_main | ec8eb3ad7a1d | Dương Tuấn Minh | runs/20261204-122001_eval-test-e2_main_qwen3_1_7b_five_seeds_train500_ec8eb3ad7a1d |
| 2026-12-04T12:21:54+00:00 | eval-test e2_main_qwen3_1_7b_five_seeds_train500 | test_main | ec8eb3ad7a1d | Dương Tuấn Minh | runs/20261204-122154_estimator-eval-test_main_ec8eb3ad7a1d |
| 2026-12-04T12:25:32+00:00 | eval-test e4_b_min_256_qwen3_1_7b_five_seeds | test_main | fd69a1f1fbb0 | Dương Tuấn Minh | runs/20261204-122407_eval-test-e4_b_min_256_qwen3_1_7b_five_seeds_fd69a1f1fbb0 |
| 2026-12-04T12:27:25+00:00 | eval-test e4_drop_ans_type_qwen3_1_7b_five_seeds | test_main | f895ef1bf21a | Dương Tuấn Minh | runs/20261204-122600_eval-test-e4_drop_ans_type_qwen3_1_7b_five_seeds_f895ef1bf21a |
| 2026-12-04T12:29:12+00:00 | eval-test e4_drop_consistency_qwen3_1_7b_five_seeds | test_main | fce9fae093cf | Dương Tuấn Minh | runs/20261204-122752_eval-test-e4_drop_consistency_qwen3_1_7b_five_seeds_fce9fae093cf |
| 2026-12-04T12:30:59+00:00 | eval-test e4_drop_local_conf_qwen3_1_7b_five_seeds | test_main | 09b58e2c25ea | Dương Tuấn Minh | runs/20261204-122939_eval-test-e4_drop_local_conf_qwen3_1_7b_five_seeds_09b58e2c25ea |
| 2026-12-04T12:32:47+00:00 | eval-test e4_drop_trend_qwen3_1_7b_five_seeds | test_main | 6848f5d5b6c8 | Dương Tuấn Minh | runs/20261204-123126_eval-test-e4_drop_trend_qwen3_1_7b_five_seeds_6848f5d5b6c8 |
| 2026-12-04T12:34:27+00:00 | eval-test e4_k_2_qwen3_1_7b_five_seeds | test_main | 426f8760825a | Dương Tuấn Minh | runs/20261204-123310_eval-test-e4_k_2_qwen3_1_7b_five_seeds_426f8760825a |
| 2026-12-04T12:36:18+00:00 | eval-test e4_k_8_qwen3_1_7b_five_seeds | test_main | 247e5b93b0ec | Dương Tuấn Minh | runs/20261204-123459_eval-test-e4_k_8_qwen3_1_7b_five_seeds_247e5b93b0ec |
| 2026-12-04T12:38:14+00:00 | eval-test e4_l_max_2048_qwen3_1_7b_five_seeds | test_main | faffc52d97b6 | Dương Tuấn Minh | runs/20261204-123643_eval-test-e4_l_max_2048_qwen3_1_7b_five_seeds_faffc52d97b6 |
| 2026-12-04T12:40:20+00:00 | eval-test e4_l_max_512_qwen3_1_7b_five_seeds | test_main | 1525d5b95862 | Dương Tuấn Minh | runs/20261204-123845_eval-test-e4_l_max_512_qwen3_1_7b_five_seeds_1525d5b95862 |
| 2026-12-04T12:42:12+00:00 | eval-test e4_logreg_qwen3_1_7b_five_seeds | test_main | 126f845a80d8 | Dương Tuấn Minh | runs/20261204-124048_eval-test-e4_logreg_qwen3_1_7b_five_seeds_126f845a80d8 |
| 2026-12-04T12:44:27+00:00 | eval-test e4_m_128_qwen3_1_7b_five_seeds | test_main | 1605641a6392 | Dương Tuấn Minh | runs/20261204-124243_eval-test-e4_m_128_qwen3_1_7b_five_seeds_1605641a6392 |
| 2026-12-04T12:45:58+00:00 | eval-test e4_m_512_qwen3_1_7b_five_seeds | test_main | 6f510a525d60 | Dương Tuấn Minh | runs/20261204-124452_eval-test-e4_m_512_qwen3_1_7b_five_seeds_6f510a525d60 |
| 2026-12-04T12:48:09+00:00 | eval-test e4_no_b_max_qwen3_1_7b_five_seeds | test_main | 367b46a2e768 | Dương Tuấn Minh | runs/20261204-124608_eval-test-e4_no_b_max_qwen3_1_7b_five_seeds_367b46a2e768 |
| 2026-12-04T12:50:20+00:00 | eval-test e4_no_mu_min_qwen3_1_7b_five_seeds | test_main | 1feb78a64bd9 | Dương Tuấn Minh | runs/20261204-124819_eval-test-e4_no_mu_min_qwen3_1_7b_five_seeds_1feb78a64bd9 |
| 2026-12-04T12:52:39+00:00 | eval-test e4_on_stop_best_probe_qwen3_1_7b_five_seeds | test_main | 32665a842fda | Dương Tuấn Minh | runs/20261204-125030_eval-test-e4_on_stop_best_probe_qwen3_1_7b_five_seeds_32665a842fda |
| 2026-12-04T12:54:53+00:00 | eval-test e4_on_stop_vote_qwen3_1_7b_five_seeds | test_main | 6d43a2c0ee9c | Dương Tuấn Minh | runs/20261204-125250_eval-test-e4_on_stop_vote_qwen3_1_7b_five_seeds_6d43a2c0ee9c |
| 2026-12-04T12:56:56+00:00 | eval-test e4_one_horizon_qwen3_1_7b_five_seeds | test_main | cbebc4e22f17 | Dương Tuấn Minh | runs/20261204-125503_eval-test-e4_one_horizon_qwen3_1_7b_five_seeds_cbebc4e22f17 |
| 2026-12-04T12:58:43+00:00 | eval-test e4_uncalibrated_qwen3_1_7b_five_seeds | test_main | fc9ea56daafe | Dương Tuấn Minh | runs/20261204-125723_eval-test-e4_uncalibrated_qwen3_1_7b_five_seeds_fc9ea56daafe |
| 2026-12-06T09:16:47+00:00 | lock p3_branch_priority_six_rollout_five_seeds | test_main | 9af4611fc162 | — | configs/locked/p3_branch_priority_six_rollout_five_seeds.yaml |
| 2026-12-06T09:21:38+00:00 | eval-test p3_branch_priority_six_rollout_five_seeds | test_main | 9af4611fc162 | Dương Tuấn Minh | runs/20261206-091653_eval-test-p3_branch_priority_six_rollout_five_seeds_9af4611fc162 |
| 2026-12-06T09:33:44+00:00 | lock p3_branch_priority_independent | test_clean | b27bf870b3a3 | — | configs/locked/p3_branch_priority_independent.yaml |
| 2026-12-07T09:50:16+00:00 | lock p3_branch_priority_independent_2_seeds | test_clean | 80bf27b89138 | — | configs/locked/p3_branch_priority_independent_2_seeds.yaml |
| 2026-12-07T09:51:32+00:00 | eval-test p3_branch_priority_independent_2_seeds | test_clean | 80bf27b89138 | Dương Tuấn Minh | runs/20261207-095018_eval-test-p3_branch_priority_independent_2_seeds_80bf27b89138 |
| 2026-12-07T10:47:10+00:00 | eval-test p3_branch_priority_independent_2_seeds | test_clean | 80bf27b89138 | Dương Tuấn Minh | runs/20261207-104548_eval-test-p3_branch_priority_independent_2_seeds_80bf27b89138 |
| 2026-12-07T19:09:14+00:00 | eval-test p3_branch_priority_independent | test_clean | b27bf870b3a3 | Dương Tuấn Minh | runs/20261207-190619_eval-test-p3_branch_priority_independent_b27bf870b3a3 |
| 2026-12-08T08:22:12+00:00 | lock p5_e2_mathematics_baselines | test_main | 208405e8ca06 | — | configs/locked/p5_e2_mathematics_baselines.yaml |
| 2026-12-08T08:22:13+00:00 | lock p5_e6_mathematics_batches | test_main | 058a416cc65e | — | configs/locked/p5_e6_mathematics_batches.yaml |
| 2026-12-08T08:38:23+00:00 | eval-test p5_e2_mathematics_baselines | test_main | 208405e8ca06 | Dương Tuấn Minh | runs/20261208-082224_eval-test-p5_e2_mathematics_baselines_208405e8ca06 |
| 2026-12-08T08:56:03+00:00 | eval-test p5_e6_mathematics_batches | test_main | 058a416cc65e | Dương Tuấn Minh | runs/20261208-083836_eval-test-p5_e6_mathematics_batches_058a416cc65e |
| 2026-12-10T04:48:27+00:00 | lock e5_online_branch_priority | test_main | f1b8b7d5a17a | — | configs/locked/e5_online_branch_priority.yaml |
| 2026-12-10T17:14:31+00:00 | lock e5_online_branch_priority_40 | test_main | 21e79755f1ef | — | configs/locked/e5_online_branch_priority_40.yaml |
| 2026-12-10T20:55:41+00:00 | eval-test e5_online_branch_priority_40 | test_main | 21e79755f1ef | Dương Tuấn Minh | runs/20261210-174132_eval-test-e5_online_branch_priority_40_21e79755f1ef |
| 2026-12-11T07:54:47+00:00 | eval-test e5_online_branch_priority | test_main | f1b8b7d5a17a | Dương Tuấn Minh | runs/20261211-054511_eval-test-e5_online_branch_priority_f1b8b7d5a17a |

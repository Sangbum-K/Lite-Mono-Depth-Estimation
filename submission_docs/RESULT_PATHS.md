# Result paths

Paths are relative to the zip root. Each run folder has `train.log`, `opt.json` (full training config), `eval/weights_N.log` (Eigen test, N = epoch − 1, so `weights_29` = epoch 30) and `analysis/weights_N/` (per-image metrics, `edges/summary.md` = boundary metrics: ≤4px = "located within +-4 px", bleeding = "pushed into background > 4 px").

| Report | Number | File |
|---|---|---|
| Table 3, Baseline (reproduction, run 1) | AbsRel 0.107, SqRel 0.821, RMSE 4.608, δ1 0.887 | `results/baseline/run1/eval/weights_29.log` |
| | ≤4px 25.4%, bleeding 27.7% | `results/baseline/run1/analysis/weights_29/edges/summary.md` |
| Sec. 2.1, Baseline (reproduction, run 2) | AbsRel 0.108, SqRel 0.828 | `results/baseline/run2/eval/weights_29.log` |
| Sec. 2.1, public checkpoint | AbsRel 0.107, SqRel 0.766 | `results/baseline/public_checkpoint/eval.log` |
| Table 3, BBD (final method, run 1) | AbsRel 0.099, SqRel 0.643, RMSE 4.318, δ1 0.894 | `results/final_bbd/run1/eval/weights_29.log` |
| | ≤4px 39.7%, bleeding 18.7% | `results/final_bbd/run1/analysis/weights_29/edges/summary.md` |
| Sec. 5.2, BBD (final method, run 2) | AbsRel 0.099, SqRel 0.645, RMSE 4.295 | `results/final_bbd/run2/eval/weights_29.log` |
| Table 3, Self-teacher | AbsRel 0.107, SqRel 0.814, ≤4px 26.2%, bleeding 27.3% | `results/controls_30ep/self_teacher/eval/weights_29.log`, `.../analysis/weights_29/edges/summary.md` |
| Table 3, Position shuffle | AbsRel 0.100, SqRel 0.674, ≤4px 34.2%, bleeding 20.5% | `results/controls_30ep/position_shuffle/eval/weights_29.log`, `.../analysis/weights_29/edges/summary.md` |
| Table 3, Params / GMACs / GPU / CPU time | 3.07M, 5.03G, 3.59 / 2.02 / 51.5 ms | `results/summary/model_cost.md` |
| Table 3, Lite-Mono-8M time | +25% / +64% / +75% | `results/summary/model_cost_sizes.md` |
| Table 3, Teacher DP2-S / DP2-H+ | AbsRel 0.108 / 0.074, ≤4px 42.1% / 51.1% | `results/teacher_depth_pro_2/{s,h}/summary.md`, `results/teacher_depth_pro_2/{s,h}/edges/summary.md` |
| Sec. 5.2, 4-decimal values, ranges, 69–72%, bootstrap | 0.0988–0.0991 vs 0.1074–0.1077 | `results/summary/final_e30_summary.md` (sections 1, 4) |
| Fig. 4, epochs 5 / 15 / 30 | | `results/summary/final_e30_summary.md` (section 1) |
| Table 4, decomposition | 11 / 81 / 8% etc. | computed from `results/summary/final_e30_summary.md` (section 1, epoch 30) |
| Table 5, improved GT | | `results/summary/improved_gt_eval.md` (section 1, column c) |
| Sec. 6.2–6.3 | | `results/summary/final_e30_summary.md` (sections 2, 2b, 3), `results/summary/improved_gt_eval.md` (sections 2, 3) |
| Table 1, 5-epoch candidates | | `results/summary/pilots_summary.md`; runs in `results/pilots_5ep/` |
| Table 1, baseline range | 0.117–0.122 / 19.3–21.7% / 25.1–28.7% | `results/baseline/run1/eval/weights_{3,4}.log`, `results/pilots_5ep/baseline_rerun/eval/weights_4.log`, `results/pilots_5ep/baseline_rerun/analysis/weights_3.log`, `.../analysis/weights_{3,4}/edges/summary.md` |
| Sec. 5.1, 5-epoch distillation variants | | `results/pilots_5ep/{bbd_*,position_shuffle_*,whole_image_h,dpt_decoder_bbd_h,self_teacher}/` |
| Sec. 2.2, error analysis | 11.5%, 28.1%, 0.260 vs 0.086 | `results/baseline/run1/analysis/weights_29/summary.md` |
| Sec. 2.2, loss analysis | 68 / 50 / 35 / 29 / 26%, 33%, 35% vs 25% | `results/baseline/run1/analysis/weights_29/loss_preference.md` |
| Sec. 4.1, λ | 0.033 | `results/summary/distill_lambda_dp2_h_edge.md` |
| Sec. 5.3, scene types | | `results/summary/scene_types/summary.md` |
| Training time | 6h37m → 6h42m | `results/baseline/run2/train.log`, `results/final_bbd/run1/train.log` (last line) |
| Label generation | 7 min, 9.4 ms / 118 ms per image | `results/teacher_labels/teacher_labels_{s,h}.log`, `results/teacher_labels/dp2_{s,h}/eigen_zhou_train/meta.json` |

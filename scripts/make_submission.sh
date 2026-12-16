#!/usr/bin/env bash
# Build the code/log/result package for the HW2 final submission.
#   bash scripts/make_submission.sh
# Output: submission/HW2_Final_2023069607/ and submission/HW2_Final_2023069607.zip
# Contents: code, training/evaluation logs, metric files, run configs (opt.json).
# outputs/<run_id>/ is copied to results/<role>/<name>/ (mapping below; opt.json keeps the run id).
# The final report is submitted separately.
# Excluded: checkpoints, prediction arrays (*.npy), TensorBoard events, datasets,
#   teacher pseudo-labels, pretrained weights, figures, project notes (*.md outside outputs/),
#   the unused upstream ImageNet pre-training code, and the log of an aborted run.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
NAME=HW2_Final_2023069607
DST=$ROOT/submission/$NAME
R=$DST/results
O=$ROOT/outputs
MAP=$ROOT/submission/run_map.txt
rm -rf "$ROOT/submission"
mkdir -p "$DST"

RS=(rsync -a --prune-empty-dirs --exclude='__pycache__/' --exclude='*.pyc')
RES=("${RS[@]}" --exclude='*.npy' --exclude='*.png' --exclude='*.pdf' --exclude='loss_preference.csv')

# --- code (splits are read from vendor/Lite-Mono/splits) --------------------
"${RS[@]}" --exclude='img/' --exclude='splits/eigen/gt_depths.npz' \
  --exclude='lite-mono-pretrain-code/' --exclude='README.md' \
  vendor/Lite-Mono "$DST/vendor/"
cp vendor/changes_from_upstream.patch "$DST/vendor/"
"${RS[@]}" --exclude='*.md' --exclude='make_submission.sh' analysis scripts "$DST/"
mkdir -p "$DST/configs" "$DST/environment"
cp configs/paths.env.example "$DST/configs/"
cp environment/requirements-lock.txt "$DST/environment/"

# --- training runs: train.log, opt.json, scalars, eval/, analysis/ ----------
run() {  # run <run_id> <destination under results/>
  local src=$O/$1 dst=$R/$2
  mkdir -p "$dst"
  cp "$src/train.log" "$src/scalars_train.csv.gz" "$src/scalars_val.csv.gz" "$dst/"
  cp "$src/models/opt.json" "$dst/opt.json"
  "${RES[@]}" "$src/eval" "$src/analysis" "$dst/"
  echo "$1 $2" >> "$MAP"
}
run 20261109_baseline_unseeded  baseline/run1
run 20261201_baseline_e30_r2    baseline/run2
run 20261201_dedge_s_e30_r1     final_bbd/run1
run 20261201_dedge_s_e30_r2     final_bbd/run2
run 20261207_dself_e30_r1       controls_30ep/self_teacher
run 20261202_dshuf_s_e30_r1     controls_30ep/position_shuffle
run 20261128_baseline_rerun_e5  pilots_5ep/baseline_rerun
run 20261127_hires_decoder_e5   pilots_5ep/half_res_skip
run 20261127_hires_lite_e5      pilots_5ep/light_skip
run 20261128_dpt24_e5           pilots_5ep/dpt_decoder
run 20261127_smooth1e-4_e5      pilots_5ep/smooth_weight_1e-4
run 20261127_smoothgain10_e5    pilots_5ep/smooth_edge_gain_10
run 20261130_dedge_h_e5         pilots_5ep/bbd_teacher_h_run1
run 20261201_dedge_h_e5_r2      pilots_5ep/bbd_teacher_h_run2
run 20261130_dedge_s_e5         pilots_5ep/bbd_teacher_s
run 20261130_dshuf_h_e5         pilots_5ep/position_shuffle_h_run1
run 20261201_dshuf_h_e5_r2      pilots_5ep/position_shuffle_h_run2
run 20261130_dall_h_e5          pilots_5ep/whole_image_h
run 20261130_e24_dedge_h_e5     pilots_5ep/dpt_decoder_bbd_h
run 20261207_dself_e5           pilots_5ep/self_teacher
n_runs=$(find "$O" -maxdepth 1 -name '2026*' -type d | wc -l)
[ "$n_runs" -eq 20 ] || { echo "outputs/ has $n_runs runs, mapping has 20: update make_submission.sh"; exit 1; }

mkdir -p "$R/baseline/public_checkpoint"
cp "$O/public_kitti_640x192_eval/eval_png.log" "$R/baseline/public_checkpoint/eval.log"

# --- teacher (Depth Pro 2) on the test set and pseudo-label metadata --------
T=$R/teacher_depth_pro_2
mkdir -p "$T"
"${RES[@]}" "$O/depth_pro_2/s/analysis/" "$T/s/"
"${RES[@]}" "$O/depth_pro_2/h/analysis/" "$T/h/"
cp "$O/depth_pro_2/run_h.log" "$T/h/run.log"
cp "$O/depth_pro_2/compare_s/compare.md" "$T/compare_lite_mono_vs_s.md"
cp "$O/depth_pro_2/compare/compare.md"   "$T/compare_lite_mono_vs_s_h.md"
for d in data/processed/teacher/*/*/; do      # labels themselves are ~10 GB each
  rel=${d#data/processed/teacher/}
  mkdir -p "$R/teacher_labels/$rel"
  cp "$d/meta.json" "$R/teacher_labels/$rel"
done
cp "$O"/teacher_labels_*.log "$R/teacher_labels/"

# --- cross-run summaries and batch logs --------------------------------------
mkdir -p "$R/summary/scene_types" "$R/logs"
cp "$O"/{final_e30_summary,pilots_summary,pilots_ad,improved_gt_eval,edge_by_ambiguity,model_cost,model_cost_sizes,distill_lambda_dp2_h_edge}.md "$R/summary/"
cp "$O"/scene_types/{summary.md,picks.md,types.json} "$R/summary/scene_types/"
cp "$O"/pilots*.log "$O/fetch_improved_gt.log" "$R/logs/"

cp submission_docs/RESULT_PATHS.md "$DST/"

# --- rewrite paths inside the copied text results to the zip layout ----------
# (project-absolute -> relative, outputs/<run_id> -> results/<name>; originals in outputs/ unchanged)
python3 - "$ROOT" "$R" "$MAP" <<'EOF'
import os, re, sys
root, res, mapfile = sys.argv[1:]
runs = [l.split() for l in open(mapfile)]
subs = [(root.rstrip('/') + '/', '')]
fixed = {
    'outputs/depth_pro_2/s/analysis': 'results/teacher_depth_pro_2/s',
    'outputs/depth_pro_2/h/analysis': 'results/teacher_depth_pro_2/h',
    'outputs/depth_pro_2/run_h.log': 'results/teacher_depth_pro_2/h/run.log',
    'outputs/depth_pro_2/compare_s/compare.md': 'results/teacher_depth_pro_2/compare_lite_mono_vs_s.md',
    'outputs/depth_pro_2/compare/compare.md': 'results/teacher_depth_pro_2/compare_lite_mono_vs_s_h.md',
    'outputs/depth_pro_2/compare_s': 'results/teacher_depth_pro_2',
    'outputs/depth_pro_2/compare': 'results/teacher_depth_pro_2',
    'outputs/depth_pro_2/s': 'results/teacher_depth_pro_2/s',
    'outputs/depth_pro_2/h': 'results/teacher_depth_pro_2/h',
    'outputs/depth_pro_2': 'results/teacher_depth_pro_2',
    'outputs/public_kitti_640x192_eval/eval_png.log': 'results/baseline/public_checkpoint/eval.log',
    'outputs/public_kitti_640x192_eval': 'results/baseline/public_checkpoint',
    'outputs/scene_types': 'results/summary/scene_types',
    'data/processed/teacher': 'results/teacher_labels',
}
for f in ['final_e30_summary', 'pilots_summary', 'pilots_ad', 'improved_gt_eval', 'edge_by_ambiguity',
          'model_cost', 'model_cost_sizes', 'distill_lambda_dp2_h_edge']:
    fixed[f'outputs/{f}.md'] = f'results/summary/{f}.md'
subs += sorted(fixed.items(), key=lambda kv: -len(kv[0]))
subs += [(f'outputs/{rid}/models/opt.json', f'results/{new}/opt.json') for rid, new in runs]
subs += [(f'outputs/{rid}', f'results/{new}') for rid, new in runs]
subs += [(rid, new) for rid, new in sorted(runs, key=lambda r: -len(r[0]))]
subs += [('outputs/pilots', 'results/logs/pilots'), ('outputs/fetch_improved_gt', 'results/logs/fetch_improved_gt'),
         ('outputs/teacher_labels_', 'results/teacher_labels/teacher_labels_'),
         ('"log_dir": "outputs"', '"log_dir": "results"')]
n = 0
for dp, _, fs in os.walk(res):
    for fn in fs:
        if not fn.endswith(('.log', '.md', '.json', '.csv', '.txt')):
            continue
        p = os.path.join(dp, fn)
        t = open(p, encoding='utf-8', errors='surrogateescape').read()
        u = t
        for a, b in subs:
            u = u.replace(a, b)
        if u != t:
            open(p, 'w', encoding='utf-8', errors='surrogateescape').write(u)
            n += 1
print(f'paths rewritten in {n} files')
EOF
rm -f "$MAP"

# --- zip --------------------------------------------------------------------
cd "$ROOT/submission"
zip -qr -X "$NAME.zip" "$NAME"
du -sh "$NAME" "$NAME.zip"

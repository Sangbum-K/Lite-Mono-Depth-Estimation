#!/usr/bin/env bash
# 5-epoch pilots for the intermediate report, run ONE AT A TIME (15GB RAM: never run two trainings
# or a training plus analysis together). Each pilot: train 5 epochs -> Eigen eval of weights_4 ->
# failure analysis (no figures) -> edge offsets. Finished pilots (eval log present) are skipped, so
# the script can simply be started again after a crash. Order: B, A-lite, C, A (cheapest first).
# If training is OOM-killed it is retried once with 2 data workers; if that also fails the script
# stops (it does not run on to the next pilot) so nothing is launched into a memory-starved machine.
# Never edit this file in place while it runs (bash reads it lazily): write a new file and mv it.
#
# Base (baseline rerun) runs only when named: scripts/run_pilots.sh Base
# Usage (from a normal terminal):
#   nohup scripts/run_pilots.sh > outputs/pilots.log 2>&1 &
#   scripts/run_pilots.sh B C          # only some pilots
#   scripts/run_pilots.sh E            # candidate E (Depth Pro 2 decoder, width 24)
#   LAM=<lambda> scripts/run_pilots.sh Dedge Dshuf Dall DedgeS EDedge   # candidate D (DP2 teacher distillation)
#   LAM=0.033 scripts/run_pilots.sh Dedge2 Dshuf2 FS1 FBase FS2        # (12-01) 2nd D pilots + 30-epoch final runs
#   LAM=0.033 scripts/run_pilots.sh Dself                               # (12-07) E16 self-teacher control
#   LAM=0.033 scripts/run_pilots.sh FSelf                               # (12-07) E16 self-teacher, 30 epochs
# Progress: scripts/pilot_status.py [--watch]  (or tail -f outputs/pilots.log / outputs/<run>/train.log)
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/configs/paths.env"
PY="$ROOT/.venv/bin/python"
WORKERS="${WORKERS:-6}"   # train-loader workers (val loader uses 1); falls back to 2 on OOM
# Data loading is CPU-bound (PNG decode + 4-scale Lanczos resize, ~150 ms/sample/worker). One thread
# per worker stops OpenMP/BLAS thread pools (33 threads/worker) from fighting over the 16 CPU threads.
# Training runs on the GPU, so this changes speed only.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# only one instance at a time, and never next to another training (two trainings = OOM on 15GB)
exec 9>"$OUTPUT_ROOT/.run_pilots.lock"
flock -n 9 || { echo "run_pilots.sh is already running (see scripts/pilot_status.py)"; exit 1; }
if pgrep -f "python -u train.py" > /dev/null; then
  echo "a training (train.py) is already running; start this after it ends (scripts/pilot_status.py)"; exit 1
fi

declare -A RUN ARGS EP EVEPS   # EP: epochs (default 5); EVEPS: 0-based checkpoints to evaluate (default "3 4")
RUN[B]=20261127_smooth1e-4_e5;     ARGS[B]="--disparity_smoothness 1e-4"
RUN[Alite]=20261127_hires_lite_e5; ARGS[Alite]="--hires_decoder --hires_stem_ch 8 --hires_upsample subpixel"
RUN[C]=20261127_smoothgain10_e5;   ARGS[C]="--smooth_edge_gain 10"
RUN[A]=20261127_hires_decoder_e5;  ARGS[A]="--hires_decoder"
# baseline again with identical settings: run-to-run (training) noise of the 5-epoch protocol
RUN[Base]=20261128_baseline_rerun_e5; ARGS[Base]=""
# candidate E (2026-11-28): Depth Pro 2 / DPT decoder, width 24 (+2.0% MACs, GPU time +6-8%). Runs only when named.
RUN[E]=20261128_dpt24_e5;          ARGS[E]="--dpt_decoder --dpt_dim 24 --dpt_head_ch 16"
# candidate D (2026-11-30): Depth Pro 2 teacher distillation. One lambda for every variant, fixed before
# the runs by analysis/distill_lambda.py (outputs/distill_lambda_dp2_h_edge.md). Runs only when named.
LAM="${LAM:-}"
TH="$ROOT/data/processed/teacher/dp2_h/eigen_zhou_train"; TS="$ROOT/data/processed/teacher/dp2_s/eigen_zhou_train"
RUN[Dedge]=20261130_dedge_h_e5;      ARGS[Dedge]="--distill_path $TH --distill_weight LAMBDA --distill_region edge"
RUN[Dall]=20261130_dall_h_e5;        ARGS[Dall]="--distill_path $TH --distill_weight LAMBDA --distill_region all"
RUN[Dshuf]=20261130_dshuf_h_e5;      ARGS[Dshuf]="--distill_path $TH --distill_weight LAMBDA --distill_region shuffle"
RUN[DedgeS]=20261130_dedge_s_e5;     ARGS[DedgeS]="--distill_path $TS --distill_weight LAMBDA --distill_region edge"
RUN[EDedge]=20261130_e24_dedge_h_e5; ARGS[EDedge]="--dpt_decoder --dpt_dim 24 --dpt_head_ch 16 --distill_path $TH --distill_weight LAMBDA --distill_region edge"
# (2026-12-01) second run of Dedge / Dshuf (H2 with 2 runs each), then the 30-epoch final comparison
# (EXPERIMENT_LOG E15): D-edge with DP2-S x2 and one more 30-epoch baseline (the first is 20261109_baseline_unseeded).
RUN[Dedge2]=20261201_dedge_h_e5_r2;  ARGS[Dedge2]="${ARGS[Dedge]}"
RUN[Dshuf2]=20261201_dshuf_h_e5_r2;  ARGS[Dshuf2]="${ARGS[Dshuf]}"
RUN[FS1]=20261201_dedge_s_e30_r1;    ARGS[FS1]="${ARGS[DedgeS]}"; EP[FS1]=30; EVEPS[FS1]="4 14 29"
RUN[FBase]=20261201_baseline_e30_r2; ARGS[FBase]="";             EP[FBase]=30; EVEPS[FBase]="4 14 29"
RUN[FS2]=20261201_dedge_s_e30_r2;    ARGS[FS2]="${ARGS[DedgeS]}"; EP[FS2]=30; EVEPS[FS2]="4 14 29"
# (2026-12-02) H2 at 30 epochs: shuffle control with the same teacher (DP2-S) as the final D-edge runs
RUN[FShufS]=20261202_dshuf_s_e30_r1; ARGS[FShufS]="--distill_path $TS --distill_weight LAMBDA --distill_region shuffle"; EP[FShufS]=30; EVEPS[FShufS]="4 14 29"
# (2026-12-07) E16 self-teacher control: teacher = baseline Lite-Mono ep30 itself (analysis/make_self_teacher_labels.py),
# everything else as D-edge S (lambda, edge band). Separates "Depth Pro 2 knowledge" from "the extra loss term".
TSELF="$ROOT/data/processed/teacher/self_lm_e30/eigen_zhou_train"
RUN[Dself]=20261207_dself_e5;        ARGS[Dself]="--distill_path $TSELF --distill_weight LAMBDA --distill_region edge"
# (2026-12-07) E16 at 30 epochs (user decision after the 5-epoch result: AbsRel was not decidable at 5 epochs)
RUN[FSelf]=20261207_dself_e30_r1;   ARGS[FSelf]="${ARGS[Dself]}"; EP[FSelf]=30; EVEPS[FSelf]="4 14 29"
if [ $# -gt 0 ]; then ORDER=("$@"); else ORDER=(B Alite C A); fi

for key in "${ORDER[@]}"; do
  run="${RUN[$key]:?unknown pilot $key (B, Alite, C, A, Base, E, Dedge, Dall, Dshuf, DedgeS, EDedge, Dedge2, Dshuf2, FS1, FBase, FS2, FShufS, Dself, FSelf)}"; args="${ARGS[$key]}"
  epn="${EP[$key]:-5}"; eveps="${EVEPS[$key]:-3 4}"; last=$((epn - 1))
  if [[ "$args" == *LAMBDA* ]]; then
    [ -n "$LAM" ] || { echo "STOP: set LAM=<lambda from outputs/distill_lambda_dp2_h_edge.md> for $key"; exit 1; }
    args="${args//LAMBDA/$LAM}"
  fi
  out="$OUTPUT_ROOT/$run"; w="$out/models/weights_$last"; ana="$out/analysis/weights_$last"
  echo "=== $(date '+%F %T') pilot $key: $run ($args)"
  if [ -f "$out/eval/weights_$last.log" ] && [ -f "$ana/edges/edges.csv" ]; then echo "already done, skip"; continue; fi
  if [ ! -f "$w/depth.pth" ]; then
    ok=0
    for nw in "$WORKERS" 2; do
      rm -rf "$out"
      echo "$(date '+%F %T') training with $nw data workers, RAM available $(free -g | awk '/Mem:/{print $7}')G (progress: scripts/pilot_status.py)"
      # shellcheck disable=SC2086
      if "$ROOT/scripts/train_baseline.sh" "$run" $args --num_epochs "$epn" --num_workers "$nw" --val_num_workers 1 > /dev/null 2>&1 \
         && [ -f "$w/depth.pth" ]; then ok=1; break; fi
      echo "$(date '+%F %T') training FAILED with $nw workers (OOM? journalctl -k | grep -i 'killed process')"
      cp "$out/train.log" "$OUTPUT_ROOT/${run}_failed_w${nw}.log" 2>/dev/null
      [ "$nw" = 2 ] && break
      sleep 30
    done
    [ "$ok" = 1 ] || { echo "STOP: $key failed twice. Free RAM (close apps), then run scripts/run_pilots.sh again."; exit 1; }
  fi
  # test time needs only the model-structure flags (all --hires_* / --dpt_*); B/C flags are training-only
  # (2026-11-30) keep only the structure flags and their values: --distill_* are training-only
  evargs=""; keep=0
  for tok in $args; do
    if [[ "$tok" == --hires_* || "$tok" == --dpt_* ]]; then keep=1; evargs+=" $tok"
    elif [[ "$tok" == --* ]]; then keep=0
    elif [ "$keep" = 1 ]; then evargs+=" $tok"; fi
  done
  for ep in $eveps; do
  w="$out/models/weights_$ep"; ana="$out/analysis/weights_$ep"
  [ -f "$out/eval/weights_$ep.log" ] && [ -f "$ana/edges/edges.csv" ] && continue
  mkdir -p "$ana"
  echo "$(date '+%F %T') evaluating weights_$ep"
  # shellcheck disable=SC2086
  "$ROOT/scripts/eval_eigen.sh" "$w" "$out/eval/weights_$ep.log" $evargs --num_workers "$WORKERS" || echo "eval FAILED"
  echo "$(date '+%F %T') analysing"
  # shellcheck disable=SC2086
  "$PY" "$ROOT/analysis/baseline_failure_analysis.py" --weights "$w" --out "$ana" $evargs --num_workers "$WORKERS" --no_figs > "$ana.log" 2>&1 \
    && "$PY" "$ROOT/analysis/edge_offset.py" --analysis_dir "$ana" > "$ana.edges.log" 2>&1 || echo "analysis FAILED (see $ana.log)"
  done
  if [[ "$args" == *--distill_path* || "$epn" -gt 5 ]]; then   # 30-epoch baseline too: reference values
    # (2026-11-30) over-fitting guards: teacher-error inheritance on Eigen test, teacher-loss train/val gap
    tch=h; [[ "$args" == *dp2_s* ]] && tch=s
    for ep in $eveps; do
      ana="$out/analysis/weights_$ep"
      for t in h $tch; do
        [ -f "$ana/teacher_inheritance_$t.json" ] || "$PY" "$ROOT/analysis/teacher_inheritance.py" --run_dir "$ana" --teacher "$t" --ref_dir "$OUTPUT_ROOT/20261109_baseline_unseeded/analysis/weights_$ep" \
          > "$ana.inherit_$t.log" 2>&1 || echo "teacher_inheritance FAILED (see $ana.inherit_$t.log)"
      done
    done
    for t in h $tch; do
      # shellcheck disable=SC2086
      [ -f "$out/analysis/distill_monitor_dp2_$t.csv" ] || "$PY" "$ROOT/analysis/distill_monitor.py" --run "$out" --teacher "dp2_$t" --max_k "$last" $evargs \
        > "$out/analysis/distill_monitor_dp2_$t.log" 2>&1 || echo "distill_monitor FAILED (see $out/analysis/distill_monitor_dp2_$t.log)"
    done
  fi
  echo "$(date '+%F %T') pilot $key done"
done
"$PY" "$ROOT/analysis/pilot_summary.py"

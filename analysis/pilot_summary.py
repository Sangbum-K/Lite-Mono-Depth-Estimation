"""Table of the 5-epoch pilot runs against the baseline epoch-5 checkpoint (weights_4).

For each run it reads <analysis_dir>/per_image.csv (baseline_failure_analysis.py), summary.md
(pooled region / distance rows) and edges/edges.csv (edge_offset.py); all runs go through the
same evaluation code. Missing runs are listed as "-".

Usage: .venv/bin/python analysis/pilot_summary.py [--out outputs/pilots_summary.md]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402
from compare_models import edge_outcomes, pooled  # noqa: E402

RUNS = [  # (label, hypothesis, analysis dir relative to outputs/)
    ("Baseline (ep5)", "-", "20261109_baseline_unseeded/analysis/weights_4"),
    ("B smoothness 1e-4", "2", "20261127_smooth1e-4_e5/analysis/weights_4"),
    ("C edge gain 10", "2", "20261127_smoothgain10_e5/analysis/weights_4"),
    ("A-lite skip8+subpixel", "1", "20261127_hires_lite_e5/analysis/weights_4"),
    ("A skip48+deconv", "1", "20261127_hires_decoder_e5/analysis/weights_4"),
    ("Baseline rerun (ep5)", "-", "20261128_baseline_rerun_e5/analysis/weights_4"),
    ("E DPT decoder dim24", "1", "20261128_dpt24_e5/analysis/weights_4"),
    # 2026-11-30: Depth Pro 2 teacher distillation (lambda fixed before the pilots, EXPERIMENT_LOG E15)
    ("D-edge H", "D", "20261130_dedge_h_e5/analysis/weights_4"),
    ("D-all H", "D", "20261130_dall_h_e5/analysis/weights_4"),
    ("D-shuffle H", "D", "20261130_dshuf_h_e5/analysis/weights_4"),
    ("D-edge S", "D", "20261130_dedge_s_e5/analysis/weights_4"),
    ("E + D-edge H", "1xD", "20261130_e24_dedge_h_e5/analysis/weights_4"),
    # 2026-12-07: E16 self-teacher control (teacher = baseline ep30 itself); row shows "-" until it has been analysed
    ("D-edge self", "ctrl", "20261207_dself_e5/analysis/weights_4"),
]
COST = {"Baseline (ep5)": "5.03G", "B smoothness 1e-4": "+0%", "C edge gain 10": "+0%",
        "A-lite skip8+subpixel": "+1.7%", "A skip48+deconv": "+10.3%", "Baseline rerun (ep5)": "+0%",
        "E DPT decoder dim24": "+2.0%", "D-edge H": "+0%", "D-all H": "+0%", "D-shuffle H": "+0%",
        "D-edge S": "+0%", "E + D-edge H": "+2.0%", "D-edge self": "+0%"}


def guard_cols(d, pl):
    """Over-fitting guards (2026-11-30): flat-region AbsRel (texture copying), transmissive-point
    AbsRel (GT-ambiguous, should not move), AbsRel on DP2-H-wrong pixels and the share of those
    copied (teacher_inheritance.py), teacher-loss gap val_clean - train_fix at the last monitored
    checkpoint (distill_monitor.py, edge band)."""
    out = ["{:.3f}".format(pl["region_rgb_flat"][0]), "{:.3f}".format(pl["region_disc_far_enclosed"][0])]
    ti = os.path.join(d, "teacher_inheritance_h.json")
    if os.path.exists(ti):
        j = json.load(open(ti))["run"]
        out += ["{:.3f}".format(j["abs_rel_teacher_wrong"]), "{:.1%}".format(j["copied"])]
    else:
        out += ["-", "-"]
    mon = os.path.join(os.path.dirname(os.path.dirname(d)), "analysis", "distill_monitor_dp2_h.csv")
    if os.path.exists(mon):
        r = list(csv.DictReader(open(mon)))
        r = [x for x in r if x["checkpoint"] == os.path.basename(d)] or r[-1:]
        out.append("{:+.4f}".format(float(r[0]["gap_edge"])))
    else:
        out.append("-")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(B.ROOT, "outputs/pilots_summary.md"))
    opt = p.parse_args()
    rows = []
    for label, hyp, rel in RUNS:
        d = os.path.join(B.ROOT, "outputs", rel)
        if not os.path.exists(os.path.join(d, "per_image.csv")):
            rows.append([label, hyp, COST[label]] + ["-"] * 14)
            continue
        r = list(csv.DictReader(open(os.path.join(d, "per_image.csv"))))
        m = {k: np.mean([float(x[k]) for x in r]) for k in ("abs_rel", "sq_rel", "rmse", "a1")}
        pl = pooled(d)
        has_edges = os.path.exists(os.path.join(d, "edges", "edges.csv"))
        eo = edge_outcomes(d) if has_edges else None
        f = lambda k: "{:.1%}".format(eo[k]) if eo else "-"
        rows.append([label, hyp, COST[label], "{:.3f}".format(m["abs_rel"]), "{:.3f}".format(m["sq_rel"]),
                     "{:.3f}".format(m["rmse"]), "{:.3f}".format(m["a1"]),
                     "{:.3f}".format(pl["dist_0-20m"][0]), "{:.3f}".format(pl["region_disc_near_side"][0]),
                     f("within +-4 px"), f("into background > 4 px"), f("foreground missed")] + guard_cols(d, pl))
    head = ["run", "hyp.", "MACs", "AbsRel", "SqRel", "RMSE", "d1", "AbsRel 0-20m", "AbsRel object side of edge",
            "edge within 4px", "bleed into bg >4px", "fg missed",
            "AbsRel flat", "AbsRel transmissive", "AbsRel DP2-H-wrong px", "DP2-H errors copied", "teacher-loss gap"]
    md = ["# 5-epoch pilots vs baseline epoch 5 (Eigen test, same evaluation code)", "",
          "| " + " | ".join(head) + " |", "|---|---|---|" + "---:|" * (len(head) - 3)]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    md += ["", "Runs are unseeded: treat differences smaller than the epoch-to-epoch spread of the baseline as noise.",
           "Guards: AbsRel flat = pixels off RGB edges; transmissive = background points enclosed by nearer points "
           "(glass/fence, GT-ambiguous); DP2-H-wrong px = DP2-H off by > 1.25x; copied = share of those the model also "
           "gets > 1.25x wrong in the same direction; teacher-loss gap = val_clean - train_fix teacher loss (edge band)."]
    open(opt.out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

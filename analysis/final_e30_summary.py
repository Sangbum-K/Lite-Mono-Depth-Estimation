"""Final 30-epoch comparison of EXPERIMENT_LOG E15: D-edge with the DP2-S teacher (2 runs) vs the
baseline (2 runs), Eigen test, same evaluation code as every pilot.

Pre-registered claim rule: "improved" only if BOTH distilled runs have a lower Eigen AbsRel at
epoch 30 than BOTH baseline runs (ranges do not overlap). Edge metrics are the mechanism check.

Sections: (1) main metrics at epochs 5 / 15 / 30, (2) edge outcomes split by photometric-loss
ambiguity (H3, groups from analysis/edge_by_ambiguity.py), (3) over-fitting guards at epoch 30
(flat / transmissive AbsRel, teacher_inheritance.py vs DP2-H, distill_monitor.py teacher-loss gap
per epoch), (4) per-image paired comparison at epoch 30 (each D run vs each baseline run).
The D-shuffle S run (band rolled from another image, added 2026-12-02, one run) is listed for reference
(H2 at 30 epochs); it is not part of the pre-registered rule. The self-teacher run (E16, teacher = baseline
epoch-30 predictions, same loss/band rule, one run, added 2026-12-08) is listed the same way.

Usage: .venv/bin/python analysis/final_e30_summary.py [--out outputs/final_e30_summary.md]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402
import edge_by_ambiguity as EA  # noqa: E402
from compare_models import edge_outcomes, pooled  # noqa: E402

RUNS = [("Baseline 1", "20261109_baseline_unseeded", "base"),
        ("Baseline 2", "20261201_baseline_e30_r2", "base"),
        ("D-edge S 1", "20261201_dedge_s_e30_r1", "D"),
        ("D-edge S 2", "20261201_dedge_s_e30_r2", "D"),
        ("D-shuffle S (ref, 1 run)", "20261202_dshuf_s_e30_r1", "shuf"),   # H2 control at 30 epochs, not in the rule
        ("Self-teacher (ref, 1 run)", "20261207_dself_e30_r1", "self")]   # E16 H6 control: teacher = baseline ep30, not in the rule
EPOCHS = (4, 14, 29)
ONLY_LM = os.path.join(B.ROOT, "outputs/depth_pro_2/compare_s/only_lm.npy")   # 23 LM-specific failures (E15 H6)


def ana(run, k):
    return os.path.join(B.ROOT, "outputs", run, "analysis", "weights_{}".format(k))


def per_image(d):
    return list(csv.DictReader(open(os.path.join(d, "per_image.csv"))))


def ambiguity_split(d, groups):
    st = {}
    for r in csv.DictReader(open(os.path.join(d, "edges", "edges.csv"))):
        k = EA.edge_key(r)
        if k in groups:
            st[k] = (groups[k], r["status"], float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan)
    assert len(st) == len(groups)
    g = np.array([v[0] for v in st.values()])
    loc = np.array([v[1] == "located" for v in st.values()])
    off = np.array([v[2] for v in st.values()])
    miss = np.array([v[1] == "fg_missed" for v in st.values()])
    out = {}
    for name, m in (("amb", g), ("other", ~g)):
        out[name] = dict(bleed=(loc & (off > 4))[m].mean(), within=(loc & (np.abs(off) <= 4))[m].mean(), missed=miss[m].mean())
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(B.ROOT, "outputs", "final_e30_summary.md"))
    opt = p.parse_args()
    only = np.load(ONLY_LM)
    md = ["# Final 30-epoch comparison (EXPERIMENT_LOG E15): D-edge, DP2-S teacher vs baseline", "",
          "Eigen test 697 images, median scaling, same evaluation code. lambda 0.033, edge ratio 1.25, band 4 "
          "(fixed before the pilots). Runs unseeded.", "",
          "## 1. Main metrics", "",
          "| run | epoch | AbsRel | SqRel | RMSE | RMSE log | d1 | AbsRel 0-20m | AbsRel object side of edge | "
          "edge within 4px | bleed into bg >4px | fg missed | AbsRel LM-only failures (23) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    final = {}
    for label, run, kind in RUNS:
        for k in EPOCHS:
            d = ana(run, k)
            r = per_image(d)
            m = {c: np.array([float(x[c]) for x in r]) for c in ("abs_rel", "sq_rel", "rmse", "rmse_log", "a1")}
            pl, eo = pooled(d), edge_outcomes(d)
            if k == EPOCHS[-1]:
                final[label] = (kind, m["abs_rel"], d)
            md.append("| {} | {} | {:.4f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.1%} | {:.1%} | {:.1%} | {:.3f} |".format(
                label, k + 1, m["abs_rel"].mean(), m["sq_rel"].mean(), m["rmse"].mean(), m["rmse_log"].mean(), m["a1"].mean(),
                pl["dist_0-20m"][0], pl["region_disc_near_side"][0], eo["within +-4 px"], eo["into background > 4 px"],
                eo["foreground missed"], m["abs_rel"][only].mean()))
    base = [v[1].mean() for v in final.values() if v[0] == "base"]
    dist = [v[1].mean() for v in final.values() if v[0] == "D"]
    verdict = "PASS" if max(dist) < min(base) else "FAIL"
    md += ["", "**Pre-registered rule (epoch 30 AbsRel, both D runs below both baseline runs): {}** "
               "(baseline {:.4f}-{:.4f}, D-edge S {:.4f}-{:.4f})".format(verdict, min(base), max(base), min(dist), max(dist))]

    groups = EA.ambiguity_groups()
    amb = np.array(list(groups.values()))
    md += ["", "## 2. Edges where the photometric loss is ambiguous (H3)", "",
           "Groups fixed from the baseline-1 epoch-30 loss diagnosis (E12): {} edges, {} ({:.0%}) 'loss prefers object'.".format(
               len(amb), int(amb.sum()), amb.mean()), "",
           "| run (epoch 30) | bleed, ambiguous | bleed, other | gap | within 4px, ambiguous | within 4px, other | "
           "missed, ambiguous | missed, other |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, (kind, _, d) in final.items():
        s = ambiguity_split(d, groups)
        md.append("| {} | {:.1%} | {:.1%} | {:+.1f}%p | {:.1%} | {:.1%} | {:.1%} | {:.1%} |".format(
            label, s["amb"]["bleed"], s["other"]["bleed"], 100 * (s["amb"]["bleed"] - s["other"]["bleed"]),
            s["amb"]["within"], s["other"]["within"], s["amb"]["missed"], s["other"]["missed"]))

    # (2026-12-02, exploratory, NOT pre-registered) split again by the teacher's own outcome on the same edge
    t_st = {}
    for r in csv.DictReader(open(os.path.join(B.ROOT, "outputs/depth_pro_2/s/analysis/edges/edges.csv"))):
        k = EA.edge_key(r)
        if k in groups:
            off = float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan
            t_st[k] = "within" if r["status"] == "located" and abs(off) <= 4 else (
                "bleed" if r["status"] == "located" and off > 4 else "other")
    md += ["", "### 2b. Conditioned on the teacher's own result at the same edge (exploratory, added after the results)", "",
           "DP2-S run on the test image, same edge_offset.py rule. Teacher bleeds on {:.1%} of ambiguous edges vs {:.1%} of "
           "other edges; within 4 px on {:.1%} vs {:.1%}.".format(
               np.mean([t_st[k] == "bleed" for k in groups if groups[k]]), np.mean([t_st[k] == "bleed" for k in groups if not groups[k]]),
               np.mean([t_st[k] == "within" for k in groups if groups[k]]), np.mean([t_st[k] == "within" for k in groups if not groups[k]])), "",
           "| run (epoch 30) | bleed: ambiguous, teacher within 4px | bleed: ambiguous, teacher bleeds | "
           "bleed: other, teacher within 4px | bleed: other, teacher bleeds |", "|---|---:|---:|---:|---:|"]
    sets = {(a, t): [k for k in groups if groups[k] == a and t_st[k] == t] for a in (True, False) for t in ("within", "bleed")}
    for label, (kind, _, d) in final.items():
        st = {}
        for r in csv.DictReader(open(os.path.join(d, "edges", "edges.csv"))):
            k = EA.edge_key(r)
            if k in groups:
                st[k] = r["status"] == "located" and r["offset_px"] not in ("", "nan") and float(r["offset_px"]) > 4
        md.append("| {} | ".format(label) + " | ".join("{:.1%}".format(np.mean([st[k] for k in sets[(a, t)]]))
                                                     for a in (True, False) for t in ("within", "bleed")) + " |")
    md.append("")
    md.append("Edges per cell: " + ", ".join("{} / teacher {}: {}".format("ambiguous" if a else "other", t, len(sets[(a, t)]))
                                           for a in (True, False) for t in ("within", "bleed")) + ".")

    md += ["", "## 3. Over-fitting guards (epoch 30)", "",
           "| run | AbsRel flat | AbsRel transmissive | AbsRel DP2-H-wrong px | DP2-H errors copied | corr with DP2-H log error | "
           "teacher-loss gap_edge ep2-30 (min / median / max) | gap_edge ep30 | gap_all ep30 |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, run, kind in RUNS:
        d = ana(run, EPOCHS[-1])
        pl = pooled(d)
        ti = os.path.join(d, "teacher_inheritance_h.json")
        j = json.load(open(ti))["run"] if os.path.exists(ti) else None
        mon = list(csv.DictReader(open(os.path.join(B.ROOT, "outputs", run, "analysis", "distill_monitor_dp2_h.csv"))))
        ge = np.array([float(x["gap_edge"]) for x in mon[1:]])
        md.append("| {} | {:.3f} | {:.3f} | {} | {} | {} | {:+.4f} / {:+.4f} / {:+.4f} | {:+.4f} | {:+.4f} |".format(
            label, pl["region_rgb_flat"][0], pl["region_disc_far_enclosed"][0],
            "{:.3f}".format(j["abs_rel_teacher_wrong"]) if j else "-", "{:.1%}".format(j["copied"]) if j else "-",
            "{:.2f}".format(j["corr_with_teacher"]) if j else "-",
            ge.min(), np.median(ge), ge.max(), float(mon[-1]["gap_edge"]), float(mon[-1]["gap_all"])))
    md += ["", "Baseline 1 has no teacher_inheritance at epoch 30 of its own (it is the reference of the others).",
           "gap = teacher loss on val_clean (474 val images without a stereo twin in train) - on 474 fixed train images; "
           "a gap growing over epochs would mean memorised pseudo-labels."]

    md += ["", "## 4. Per-image paired comparison (epoch 30 AbsRel)", "",
           "| D run | baseline run | images where D is better | mean difference | bootstrap 95% interval |", "|---|---|---:|---:|---|"]
    rng = np.random.default_rng(0)
    for dl, (dk, da, _) in final.items():
        if dk != "D":
            continue
        for bl, (bk, ba, _) in final.items():
            if bk != "base":
                continue
            diff = da - ba
            boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
            md.append("| {} | {} | {:.1%} | {:+.4f} | [{:+.4f}, {:+.4f}] |".format(
                dl, bl, (diff < 0).mean(), diff.mean(), *np.percentile(boot, [2.5, 97.5])))
    md += ["", "Bootstrap over test images only (training randomness is the run-to-run spread in section 1)."]
    open(opt.out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

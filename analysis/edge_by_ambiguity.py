"""H3 (EXPERIMENT_LOG E15): is the bleeding reduction concentrated on the edges where the
photometric loss is ambiguous?

The edge grouping is fixed once, from the E12 loss diagnosis of the baseline epoch-30 model
(outputs/20261109_baseline_unseeded/analysis/weights_29/loss_preference.csv), with exactly the rule of
analysis/loss_preference.py: training source frames {-1,+1}, background pixels k = 1..4 with
parallax >= 0.5 px, 'loss prefers object' when the object depth has the lower loss on more than half
of them (2,690 edges, 33% ambiguous). Every model is then scored on the SAME edges (edge_offset.py
edges.csv of that model): bleed = located and offset > 4 GT px, within = located and |offset| <= 4,
missed = fg_missed.
Prediction of H3: a distilled model lowers bleeding mostly in the 'loss prefers object' group, so the
gap between the groups (baseline epoch 30: 35% vs 24%) narrows.

Usage: .venv/bin/python analysis/edge_by_ambiguity.py [--out outputs/edge_by_ambiguity.md]
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402

DIAG = os.path.join(B.ROOT, "outputs/20261109_baseline_unseeded/analysis/weights_29/loss_preference.csv")
RUNS = [  # (label, analysis dir relative to outputs/)
    ("Baseline ep4", "20261109_baseline_unseeded/analysis/weights_3"),
    ("Baseline ep5", "20261109_baseline_unseeded/analysis/weights_4"),
    ("Baseline rerun ep4", "20261128_baseline_rerun_e5/analysis/weights_3"),
    ("Baseline rerun ep5", "20261128_baseline_rerun_e5/analysis/weights_4"),
    ("B ep5", "20261127_smooth1e-4_e5/analysis/weights_4"),
    ("C ep5", "20261127_smoothgain10_e5/analysis/weights_4"),
    ("A-lite ep5", "20261127_hires_lite_e5/analysis/weights_4"),
    ("A ep5", "20261127_hires_decoder_e5/analysis/weights_4"),
    ("E ep5", "20261128_dpt24_e5/analysis/weights_4"),
    ("D-edge H ep4", "20261130_dedge_h_e5/analysis/weights_3"),
    ("D-edge H ep5", "20261130_dedge_h_e5/analysis/weights_4"),
    ("D-shuffle H ep4", "20261130_dshuf_h_e5/analysis/weights_3"),
    ("D-shuffle H ep5", "20261130_dshuf_h_e5/analysis/weights_4"),
    ("D-all H ep4", "20261130_dall_h_e5/analysis/weights_3"),
    ("D-all H ep5", "20261130_dall_h_e5/analysis/weights_4"),
    ("D-edge S ep4", "20261130_dedge_s_e5/analysis/weights_3"),
    ("D-edge S ep5", "20261130_dedge_s_e5/analysis/weights_4"),
    ("E + D-edge H ep4", "20261130_e24_dedge_h_e5/analysis/weights_3"),
    ("E + D-edge H ep5", "20261130_e24_dedge_h_e5/analysis/weights_4"),
    ("(ref) Baseline ep30", "20261109_baseline_unseeded/analysis/weights_29"),
]


def edge_key(r):
    return (int(r["idx"]), int(r["row"]), float(r["x_jump"]))


def ambiguity_groups():
    per = {}
    for r in csv.DictReader(open(DIAG)):
        if r["set"] == "train {-1,+1}" and 1 <= int(r["k"]) <= 4 and float(r["parallax"]) >= 0.5:
            per.setdefault(edge_key(r), []).append(float(r["loss_fg"]) < float(r["loss_bg"]))
    return {k: np.mean(v) > 0.5 for k, v in per.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(B.ROOT, "outputs", "edge_by_ambiguity.md"))
    opt = p.parse_args()
    groups = ambiguity_groups()
    amb = np.array(list(groups.values()))
    md = ["# Bleeding on loss-ambiguous vs other edges (H3, EXPERIMENT_LOG E15)", "",
          "Edge groups fixed from the baseline epoch-30 loss diagnosis (E12): {} edges, {} ({:.0%}) where the photometric "
          "loss prefers the object depth on background pixels 1-4. Same edges for every model.".format(
              len(amb), int(amb.sum()), amb.mean()), "",
          "| model | bleed, loss prefers object | bleed, other | gap | within 4 px, prefers object | within 4 px, other | "
          "missed, prefers object | missed, other |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, rel in RUNS:
        path = os.path.join(B.ROOT, "outputs", rel, "edges", "edges.csv")
        if not os.path.exists(path):
            continue
        st = {}
        for r in csv.DictReader(open(path)):
            k = edge_key(r)
            if k in groups:
                off = float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan
                st[k] = (groups[k], r["status"], off)
        assert len(st) == len(groups), "{}: {} of {} edges matched".format(label, len(st), len(groups))
        g = np.array([v[0] for v in st.values()])
        loc = np.array([v[1] == "located" for v in st.values()])
        off = np.array([v[2] for v in st.values()])
        bleed = loc & (off > 4)
        within = loc & (np.abs(off) <= 4)
        miss = np.array([v[1] == "fg_missed" for v in st.values()])
        f = lambda x, m: "{:.1%}".format(x[m].mean())
        md.append("| {} | {} | {} | {:+.1f}%p | {} | {} | {} | {} |".format(
            label, f(bleed, g), f(bleed, ~g), 100 * (bleed[g].mean() - bleed[~g].mean()),
            f(within, g), f(within, ~g), f(miss, g), f(miss, ~g)))
    se = np.sqrt(0.3 * 0.7 / amb.sum())
    md += ["", "Binomial standard error of a ~30% share in the 'prefers object' group: about {:.1f}%p "
               "(ignores training randomness; compare with the two baseline runs).".format(100 * se)]
    open(opt.out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

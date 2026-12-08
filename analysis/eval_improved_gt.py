"""Re-evaluate the epoch-30 models (and the DP2 teachers) on the KITTI improved ground truth
(Uhrig et al. 2017; 11 accumulated LiDAR scans, outliers removed by stereo consistency) of the 652
Eigen-benchmark frames, to check whether the raw-LiDAR edge results of EXPERIMENT_LOG E15 are biased
by LiDAR-camera parallax (background points that the LiDAR sees next to an object but the camera
does not, which move the raw LiDAR depth jump into the object silhouette).

Same stored predictions (<analysis>/disps_eigen.npy, 697 Eigen test frames), mapped to the 652
benchmark frames; median scaling is recomputed against each GT.
  (1) metrics: raw LiDAR, our protocol (Garg crop, 1e-3 < gt < 80 m) on the 652 frames;
      improved GT with the same mask rule (only the GT changes); improved GT with the
      monodepth2 'eigen_benchmark' protocol (gt > 0, no crop; for comparison with the literature).
  (2) edge outcomes (edge_offset.py rule, unchanged) with edges found in the improved GT.
  (3) for every raw-LiDAR edge of edge_offset.py on the 652 frames, where the improved GT puts the
      same jump: the improved GT row is scanned from the foreground side like a prediction (first
      valid point at or beyond the log-midpoint of the raw fg/bg depths); its position minus the
      raw jump. The improved GT leaves holes at boundaries, so the edge is only bracketed between
      the last foreground point and the first background point (see gt_bracket). Split by the E12
      loss-ambiguity groups and by the DP2-S outcome of E15 2b; each model is re-scored as
      'certain bleed' (beyond the bracket) and 'inside bracket'.
      (The first version required a <= 4 px bracket and resolved only 3.9% of the edges; replaced
      2026-12-03 before interpreting section 3.)

Usage: .venv/bin/python analysis/eval_improved_gt.py [--gt_dir data/raw/kitti_improved_gt]
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402
import edge_by_ambiguity as EA  # noqa: E402
import edge_offset as EO  # noqa: E402

MODELS = [("Baseline 1", "20261109_baseline_unseeded/analysis/weights_29", "base"),
          ("Baseline 2", "20261201_baseline_e30_r2/analysis/weights_29", "base"),
          ("D-edge S 1", "20261201_dedge_s_e30_r1/analysis/weights_29", "D"),
          ("D-edge S 2", "20261201_dedge_s_e30_r2/analysis/weights_29", "D"),
          ("D-shuffle S (ref)", "20261202_dshuf_s_e30_r1/analysis/weights_29", "shuf"),
          ("teacher DP2-S", "depth_pro_2/s/analysis", "teacher"),
          ("teacher DP2-H", "depth_pro_2/h/analysis", "teacher")]


def bench_index():
    eig = [l.split() for l in open(os.path.join(B.LITEMONO, "splits", "eigen", "test_files.txt"))]
    pos = {(f, int(n)): i for i, (f, n, _) in enumerate(eig)}
    out = []
    for l in open(os.path.join(B.ROOT, "data/external/monodepth2/splits/eigen_benchmark/test_files.txt")):
        f, n, _ = l.split()
        out.append((pos[(f, int(n))], os.path.basename(f), int(n)))
    return out


def bench_mask(gt):
    return gt > 0


def metrics(gt, pred_disp, mask):
    depth = 1.0 / B.disp_at(pred_disp, gt.shape)
    depth = np.clip(depth * np.median(gt[mask]) / np.median(depth[mask]), B.MIN_DEPTH, B.MAX_DEPTH)
    return B.compute_errors(gt[mask], depth[mask])


def gt_bracket(gimp, y, xj, s, dfg, dbg):
    """Bracket of the raw edge (row y, jump at xj, background in direction s) in the improved GT:
    (fg_ext, bg_first) = signed distances from the raw jump (+ toward the background) of the last
    improved point on the foreground side and the first one at or beyond the log-midpoint. The
    improved GT leaves holes at boundaries (median 15 px here), so the true edge is only known to
    lie in [fg_ext, bg_first]."""
    row = gimp[y]
    x_lo, x_hi = (xj - EO.FG_REACH, xj + EO.BG_REACH) if s == 1 else (xj - EO.BG_REACH, xj + EO.FG_REACH)
    xs = np.arange(max(int(np.floor(x_lo)), 0), min(int(np.ceil(x_hi)), row.shape[0] - 1) + 1)[::s]
    xs = xs[row[xs] > 0]
    if len(xs) < 2:
        return np.nan, np.nan, "no_gt"
    hit = np.nonzero(np.log(row[xs]) >= 0.5 * (np.log(dfg) + np.log(dbg)))[0]
    if not len(hit):
        return np.nan, np.nan, "no_bg"
    if hit[0] == 0:
        return np.nan, np.nan, "no_fg"
    return s * (xs[hit[0] - 1] - xj), s * (xs[hit[0]] - xj), "bracketed"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gt_dir", default=os.path.join(B.ROOT, "data/raw/kitti_improved_gt"))
    p.add_argument("--out", default=os.path.join(B.ROOT, "outputs", "improved_gt_eval.md"))
    opt = p.parse_args()
    bench = bench_index()
    raw = np.load(os.path.join(B.LITEMONO, "splits", "eigen", "gt_depths.npz"),
                  fix_imports=True, encoding="latin1", allow_pickle=True)["data"]
    imp = []
    for i, drive, frame in bench:
        g = cv2.imread(os.path.join(opt.gt_dir, drive, "{:010d}.png".format(frame)), cv2.IMREAD_UNCHANGED)
        assert g is not None and g.shape == raw[i].shape, (drive, frame)
        imp.append(g.astype(np.float32) / 256.0)
    idxs = [b[0] for b in bench]
    bset = set(idxs)

    md = ["# Eigen benchmark (652 frames): raw LiDAR vs KITTI improved GT (EXPERIMENT_LOG E15)", "",
          "Same stored predictions as the raw-LiDAR evaluation; median scaling recomputed for each GT. "
          "Mask (a)/(b): Garg crop, 1e-3 < gt < 80 m. (c): monodepth2 eigen_benchmark, gt > 0, no crop.", "",
          "## 1. Metrics", "",
          "| model | AbsRel (a) raw LiDAR | AbsRel (b) improved, same mask | AbsRel (c) improved, benchmark | SqRel (a) | SqRel (b) | "
          "SqRel (c) | RMSE (c) | d1 (a) | d1 (c) |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    preds, final = {}, {}
    for label, rel, kind in MODELS:
        path = os.path.join(B.ROOT, "outputs", rel, "disps_eigen.npy")
        if not os.path.exists(path):
            continue
        preds[label] = (np.load(path, mmap_mode="r"), rel, kind)
        ma, mb, mc = [], [], []
        for (i, _, _), gi in zip(bench, imp):
            d = np.asarray(preds[label][0][i])
            ma.append(metrics(raw[i], d, B.eval_mask(raw[i])))
            mb.append(metrics(gi, d, B.eval_mask(gi)))
            mc.append(metrics(gi, d, bench_mask(gi)))
        ma, mb, mc = np.array(ma), np.array(mb), np.array(mc)   # columns: abs_rel sq_rel rmse rmse_log a1 a2 a3
        final[label] = (kind, ma[:, 0], mb[:, 0], mc[:, 0])
        md.append("| {} | {:.4f} | {:.4f} | {:.4f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} | {:.3f} |".format(
            label, ma[:, 0].mean(), mb[:, 0].mean(), mc[:, 0].mean(), ma[:, 1].mean(), mb[:, 1].mean(), mc[:, 1].mean(),
            mc[:, 2].mean(), ma[:, 4].mean(), mc[:, 4].mean()))
    for col, name in ((1, "(a) raw LiDAR"), (2, "(b) improved, same mask"), (3, "(c) improved, benchmark")):
        base = [v[col].mean() for v in final.values() if v[0] == "base"]
        dist = [v[col].mean() for v in final.values() if v[0] == "D"]
        md.append("")
        md.append("Rule of E15 (both D-edge runs below both baseline runs), {}: **{}** (baseline {:.4f}-{:.4f}, D-edge {:.4f}-{:.4f})".format(
            name, "PASS" if max(dist) < min(base) else "FAIL", min(base), max(base), min(dist), max(dist)))

    # (2) edge outcomes with edges found in the improved GT
    md += ["", "## 2. Edge outcomes, edges found in each GT (edge_offset.py rule unchanged)", "",
           "| model | GT | edges | within 4px | bleed into bg >4px | into fg >4px | fg missed | bg never reached |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    for label, (disps, rel, kind) in preds.items():
        for gname in ("raw LiDAR", "improved"):
            st, off = [], []
            for (i, _, _), gi in zip(bench, imp):
                g = raw[i] if gname == "raw LiDAR" else gi
                m = B.eval_mask(g)
                pred, _ = B.scaled_pred(np.asarray(disps[i]), g, m)
                for e in EO.edges_in_image(g, m, pred):
                    st.append(e[6])
                    off.append(e[5])
            st, off = np.array(st), np.array(off)
            loc = st == "located"
            md.append("| {} | {} | {} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {:.1%} |".format(
                label, gname, len(st), (loc & (np.abs(off) <= 4)).mean(), (loc & (off > 4)).mean(), (loc & (off < -4)).mean(),
                (st == "fg_missed").mean(), (st == "bg_missed").mean()))

    # (3) where does the improved GT put the raw-LiDAR edges?
    groups = EA.ambiguity_groups()
    teach = {}
    for r in csv.DictReader(open(os.path.join(B.ROOT, "outputs/depth_pro_2/s/analysis/edges/edges.csv"))):
        off = float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan
        teach[EA.edge_key(r)] = "within" if r["status"] == "located" and abs(off) <= 4 else (
            "bleed" if r["status"] == "located" and off > 4 else "other")
    impd = {i: g for (i, _, _), g in zip(bench, imp)}
    edges, br = [], {}
    for r in csv.DictReader(open(os.path.join(B.ROOT, "outputs/20261109_baseline_unseeded/analysis/weights_29/edges/edges.csv"))):
        i = int(r["idx"])
        if i not in bset:
            continue
        k = EA.edge_key(r)
        edges.append(k)
        br[k] = gt_bracket(impd[i], int(r["row"]), float(r["x_jump"]), int(r["bg_dir"]), float(r["d_fg"]), float(r["d_bg"]))
    ok = np.array([br[k][2] == "bracketed" for k in edges])
    fe = np.array([br[k][0] for k in edges])
    bf = np.array([br[k][1] for k in edges])
    md += ["", "## 3. Raw-LiDAR edges located in the improved GT", "",
           "{} raw edges (edge_offset.py, baseline-1 file; the edge list does not depend on the model) on the 652 frames. "
           "The improved GT has holes at boundaries, so each raw edge is bracketed: fg_ext = last improved foreground point, "
           "bg_first = first improved point at or beyond the log-midpoint of the raw fg/bg depths, both in GT px from the raw "
           "jump, + toward the background. fg_ext > 4: the object certainly extends > 4 px past the raw jump (raw edge "
           "inside the object); bg_first < -4: raw edge certainly outside.".format(len(edges)), "",
           "Status: " + ", ".join("{} {:.1%}".format(t, np.mean([br[k][2] == t for k in edges]))
                                  for t in ("bracketed", "no_fg", "no_bg", "no_gt")) +
           "; bracket width (bg_first - fg_ext) median {:.0f} px, quartiles {:.0f}-{:.0f}.".format(
               *np.percentile((bf - fe)[ok], [50, 25, 75])), "",
           "| edge group | edges | bracketed | fg_ext median | fg_ext > +2 px | fg_ext > +4 px (raw inside object) | "
           "bg_first < -4 px (raw outside) | width <= 8 px: midpoint shift median |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    sel_defs = [("all", lambda k: True),
                ("loss-ambiguous (E12)", lambda k: k in groups and bool(groups[k])),
                ("other (E12)", lambda k: k in groups and not bool(groups[k])),
                ("DP2-S within 4px", lambda k: teach.get(k) == "within"),
                ("DP2-S bleeds", lambda k: teach.get(k) == "bleed"),
                ("ambiguous, DP2-S within", lambda k: k in groups and bool(groups[k]) and teach.get(k) == "within"),
                ("ambiguous, DP2-S bleeds", lambda k: k in groups and bool(groups[k]) and teach.get(k) == "bleed"),
                ("other, DP2-S bleeds", lambda k: k in groups and not bool(groups[k]) and teach.get(k) == "bleed")]
    for name, f in sel_defs:
        m = np.array([f(k) for k in edges])
        o = m & ok
        narrow = o & (bf - fe <= 8)
        md.append("| {} | {} | {:.1%} | {:+.1f} | {:.1%} | {:.1%} | {:.1%} | {} |".format(
            name, m.sum(), o.sum() / max(m.sum(), 1), np.median(fe[o]), (fe[o] > 2).mean(), (fe[o] > 4).mean(),
            (bf[o] < -4).mean(), "{:+.1f} (n={})".format(np.median(0.5 * (fe + bf)[narrow]), narrow.sum()) if narrow.sum() else "-"))

    md += ["", "### 3b. Model edges at the bracketed raw edges", "",
           "Same edges for every model. 'bleed raw' = located and offset > 4 px from the raw jump (E15 metric). "
           "'certain bleed' = located and offset > bg_first + 4 px: the prediction is still at foreground depth more than "
           "4 px beyond the first improved background point, so it bleeds whatever the true edge inside the bracket is "
           "(a lower bound of bleeding). 'inside bracket' = fg_ext - 4 <= offset <= bg_first + 4.", "",
           "| model | edges | bleed raw | certain bleed | certain bleed, ambiguous | certain bleed, other | "
           "inside bracket | inside bracket, ambiguous | inside bracket, other |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, (disps, rel, kind) in preds.items():
        f = os.path.join(B.ROOT, "outputs", rel, "edges", "edges.csv")
        if not os.path.exists(f):
            continue
        mo = {}
        for r in csv.DictReader(open(f)):
            k = EA.edge_key(r)
            if k in br and br[k][2] == "bracketed":
                o = float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan
                mo[k] = (r["status"] == "located", o, br[k][0], br[k][1])
        ks = list(mo)
        loc = np.array([mo[k][0] for k in ks])
        off = np.array([mo[k][1] for k in ks])
        a_ = np.array([mo[k][2] for k in ks])
        b_ = np.array([mo[k][3] for k in ks])
        amb = np.array([k in groups and bool(groups[k]) for k in ks])
        oth = np.array([k in groups and not bool(groups[k]) for k in ks])
        cb = loc & (off > b_ + 4)
        ib = loc & (off >= a_ - 4) & (off <= b_ + 4)
        md.append("| {} | {} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {:.1%} | {:.1%} |".format(
            label, len(ks), (loc & (off > 4)).mean(), cb.mean(), cb[amb].mean(), cb[oth].mean(),
            ib.mean(), ib[amb].mean(), ib[oth].mean()))
    md += ["", "Teachers run on full-resolution images; Lite-Mono predictions are resized from 192x640 "
               "(~1.94 GT px per network px), so 4 px is about 2 network px."]
    open(opt.out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

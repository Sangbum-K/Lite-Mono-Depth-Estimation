"""Does a distilled student inherit the teacher's errors? (Eigen test, LiDAR GT)

Reads saved predictions (disps_eigen.npy, written by baseline_failure_analysis.py) of
  - the teacher   (outputs/depth_pro_2/<h|s>/analysis)
  - a reference   (default: baseline epoch 5, outputs/20261109_baseline_unseeded/analysis/weights_4)
  - the run       (--run_dir, an analysis dir of the distilled model)
and median-scales each one per image exactly like the evaluation (80 m cap, Garg crop).

Teacher-wrong pixel = teacher off by more than 1.25x (the delta_1 threshold) against LiDAR.
Reported, pooled over all valid pixels of the 697 images:
  - AbsRel of reference and run on teacher-wrong / teacher-right pixels
  - "copied" = share of teacher-wrong pixels where the model is also off by > 1.25x in the same
    direction (too near / too far) as the teacher
  - correlation of the model's log error with the teacher's log error
Inheritance shows as: run AbsRel on teacher-wrong pixels above the reference, a higher copied
share, and a higher error correlation, while teacher-right pixels improve.

Usage: .venv/bin/python analysis/teacher_inheritance.py --run_dir outputs/<run>/analysis/weights_4 [--teacher h]
Output: <run_dir>/teacher_inheritance_<teacher>.md and .json
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402

THR = 1.25


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--ref_dir", default=os.path.join(B.ROOT, "outputs/20261109_baseline_unseeded/analysis/weights_4"))
    p.add_argument("--teacher", default="h", choices=["h", "s"])
    opt = p.parse_args()
    t_dir = os.path.join(B.ROOT, "outputs", "depth_pro_2", opt.teacher, "analysis")
    disps = {name: np.load(os.path.join(d, "disps_eigen.npy"), mmap_mode="r")
             for name, d in (("teacher", t_dir), ("ref", opt.ref_dir), ("run", opt.run_dir))}
    gts = np.load(os.path.join(B.LITEMONO, "splits", "eigen", "gt_depths.npz"),
                  fix_imports=True, encoding="latin1", allow_pickle=True)["data"]
    assert all(len(d) == len(gts) for d in disps.values())

    logerr = {k: [] for k in disps}
    gt_all = []
    for i, gt in enumerate(gts):
        mask = B.eval_mask(gt)
        g = gt[mask]
        gt_all.append(g)
        for k, d in disps.items():
            pred, _ = B.scaled_pred(np.asarray(d[i], dtype=np.float32), gt, mask)
            logerr[k].append(np.log(pred[mask]) - np.log(g))
    g = np.concatenate(gt_all)
    e = {k: np.concatenate(v) for k, v in logerr.items()}
    t_wrong = np.abs(e["teacher"]) > np.log(THR)

    res = {"n_pixels": int(len(g)), "teacher_wrong_frac": float(t_wrong.mean())}
    for k in ("ref", "run"):
        absrel = np.abs(np.exp(e[k]) - 1.0)          # |pred - gt| / gt
        wrong = np.abs(e[k]) > np.log(THR)
        same_dir = np.sign(e[k]) == np.sign(e["teacher"])
        res[k] = dict(
            abs_rel_all=float(absrel.mean()),
            abs_rel_teacher_wrong=float(absrel[t_wrong].mean()),
            abs_rel_teacher_right=float(absrel[~t_wrong].mean()),
            copied=float((wrong & same_dir)[t_wrong].mean()),
            corr_with_teacher=float(np.corrcoef(e[k], e["teacher"])[0, 1]),
        )
    out = os.path.join(opt.run_dir, "teacher_inheritance_{}".format(opt.teacher))
    json.dump(dict(res, run_dir=opt.run_dir, ref_dir=opt.ref_dir, teacher=opt.teacher), open(out + ".json", "w"), indent=2)
    rows = [("AbsRel, all pixels", "abs_rel_all"), ("AbsRel, teacher-wrong pixels", "abs_rel_teacher_wrong"),
            ("AbsRel, teacher-right pixels", "abs_rel_teacher_right"),
            ("teacher-wrong pixels also wrong in the same direction", "copied"),
            ("corr(log error, teacher log error)", "corr_with_teacher")]
    md = ["# Teacher error inheritance (teacher DP2-{}, Eigen test, pooled pixels)".format(opt.teacher.upper()), "",
          "run: `{}`  ref: `{}`".format(os.path.relpath(opt.run_dir, B.ROOT), os.path.relpath(opt.ref_dir, B.ROOT)), "",
          "Teacher-wrong = teacher off by > 1.25x vs LiDAR: {:.1%} of {} pixels.".format(res["teacher_wrong_frac"], res["n_pixels"]), "",
          "| | ref | run | run - ref |", "|---|---:|---:|---:|"]
    for label, k in rows:
        a, b = res["ref"][k], res["run"][k]
        md.append("| {} | {:.4f} | {:.4f} | {:+.4f} |".format(label, a, b, b - a))
    open(out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

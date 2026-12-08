"""Qualitative figures for the final report (EXPERIMENT_LOG E15): what the Depth Pro 2 teacher told the
student, and what the student found before (baseline) and after (D-edge, DP2-S teacher) distillation.
No new evaluation numbers: Eigen test predictions are the saved disps_eigen.npy of each analysis dir;
only the training-image panels run the two networks (on the CPU, a handful of images).

Output: outputs/final_figures/ (bulk visualisation; copy the ones used to reports/figures/)
  train_pseudo_labels.png   training images: RGB | DP2-S pseudo-label (what the student is trained towards) |
                            edge band where the teacher loss applies | shuffle band (control) |
                            baseline ep30 | D-edge S ep30 on the same training image
  test_<category>.png       Eigen test rows: RGB | DP2-S (teacher, run on the test image) | baseline ep30 |
                            D-edge S ep30 | AbsRel change at LiDAR points (blue = distilled better)
     categories: largest_gain, typical, regression (distilled worse), lm_only_failures (the 23 images of E15 H6),
                 teacher_copied (DP2-S wrong, distilled copies it, baseline right), per_drive_a/b (one image per drive)
  edge_<category>.png       zoom on single LiDAR edges (edge_offset.py, same edges for every model) + depth profile
                            along the GT row: ambiguous_fixed, ambiguous_still_bleeding, other_fixed, distilled_worse
                            ("ambiguous" = the photometric loss prefers the object depth there, E12 / edge_by_ambiguity.py)
  progress.png              epochs 5 / 15 / 30 of baseline and D-edge S
  index.md                  every row: test index, drive, frame, per-image AbsRel, why it was picked

Usage: .venv/bin/python analysis/final_figures.py   (CPU only, safe next to a training run)
"""
import csv
import os
import sys
from collections import Counter

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402
import edge_by_ambiguity as EA  # noqa: E402

O = os.path.join(B.ROOT, "outputs")
BASE = os.path.join(O, "20261109_baseline_unseeded")
DIST = os.path.join(O, "20261201_dedge_s_e30_r1")
TEACH = os.path.join(O, "depth_pro_2/s/analysis")
TLABEL = os.path.join(B.ROOT, "data/processed/teacher/dp2_s/eigen_zhou_train/inv_depth.f16.npy")
OUT = os.path.join(O, "final_figures")
ONLY_LM = os.path.join(O, "depth_pro_2/compare_s/only_lm.npy")
EP = 29
NAMES = ["RGB", "DP2-S (teacher)", "baseline ep30 (no teacher)", "D-edge S ep30 (distilled)"]
index_md = []


def per_image(d):
    return np.array([float(r["abs_rel"]) for r in csv.DictReader(open(os.path.join(d, "per_image.csv")))])


def norm_disp(disp, lo=None, hi=None):
    lo = np.percentile(disp, 2) if lo is None else lo
    hi = np.percentile(disp, 98) if hi is None else hi
    return np.clip((disp - lo) / max(hi - lo, 1e-9), 0, 1)


def pick(order, idx_drive, n, max_per_drive=1, used=None):
    """Greedy pick in score order with drive diversity; never reuse an image within one figure."""
    used = set() if used is None else used
    cnt, out = Counter(), []
    for i in order:
        i = int(i)
        if i in used or cnt[idx_drive[i]] >= max_per_drive:
            continue
        out.append(i)
        used.add(i)
        cnt[idx_drive[i]] += 1
        if len(out) == n:
            break
    return out


class Test:
    def __init__(self):
        self.lines = [l.strip() for l in open(os.path.join(B.LITEMONO, "splits", "eigen", "test_files.txt")) if l.strip()]
        self.drive = [l.split()[0].split("/")[1][-9:-5] for l in self.lines]
        self.gts = np.load(os.path.join(B.LITEMONO, "splits", "eigen", "gt_depths.npz"),
                           fix_imports=True, encoding="latin1", allow_pickle=True)["data"]
        self.disps = {"teacher": np.load(os.path.join(TEACH, "disps_eigen.npy"), mmap_mode="r"),
                      "base": np.load(os.path.join(BASE, "analysis/weights_{}/disps_eigen.npy".format(EP)), mmap_mode="r"),
                      "dist": np.load(os.path.join(DIST, "analysis/weights_{}/disps_eigen.npy".format(EP)), mmap_mode="r")}
        self.absrel = {"base": per_image(os.path.join(BASE, "analysis/weights_{}".format(EP))),
                       "dist": per_image(os.path.join(DIST, "analysis/weights_{}".format(EP))),
                       "teacher": per_image(TEACH)}
        self.data_path = B.read_paths_env()["KITTI_ROOT"]

    def scaled(self, i, key, disps=None):
        gt = self.gts[i]
        mask = B.eval_mask(gt)
        d = (disps if disps is not None else self.disps[key])[i]
        depth, _ = B.scaled_pred(np.asarray(d, dtype=np.float32), gt, mask)
        return depth, gt, mask

    def rgb(self, i):
        return B.load_rgb(self.data_path, self.lines[i])

    def label(self, i, why=""):
        f, fr, s = self.lines[i].split()
        return "#{} {} f{} {}".format(i, f.split("/")[1][-9:-5], fr, why).strip()


def test_sheet(T, ids, name, title, reasons):
    rows = len(ids)
    fig, axs = plt.subplots(rows, 5, figsize=(25, 2.35 * rows + 0.6), squeeze=False, layout="constrained")
    for r, i in enumerate(ids):
        rgb = T.rgb(i)
        h, w = T.gts[i].shape
        rgb = cv2.resize(rgb, (w, h))
        deps = {k: T.scaled(i, k)[0] for k in ("teacher", "base", "dist")}
        gt, mask = T.gts[i], B.eval_mask(T.gts[i])
        inv = {k: 1.0 / v for k, v in deps.items()}
        lo, hi = np.percentile(inv["base"], 2), np.percentile(inv["base"], 98)   # one colour scale per row
        axs[r, 0].imshow(rgb)
        axs[r, 0].set_ylabel(T.label(i), fontsize=9)
        for c, k in enumerate(("teacher", "base", "dist")):
            axs[r, c + 1].imshow(norm_disp(inv[k], lo, hi), cmap="magma")
            axs[r, c + 1].set_title("{}  AbsRel {:.3f}".format(NAMES[c + 1], T.absrel[k][i]), fontsize=9)
        ys, xs = np.nonzero(mask)
        eb = np.abs(deps["base"][mask] - gt[mask]) / gt[mask]
        ed = np.abs(deps["dist"][mask] - gt[mask]) / gt[mask]
        axs[r, 4].imshow(cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB), alpha=0.5)
        sc = axs[r, 4].scatter(xs, ys, c=ed - eb, s=1.0, cmap="coolwarm", vmin=-0.2, vmax=0.2, linewidths=0)
        axs[r, 4].set_title("AbsRel change at LiDAR (blue = distilled better)", fontsize=9)
        axs[r, 0].set_title("RGB  ({})".format(reasons[r]), fontsize=9)
        for a in axs[r]:
            a.set_xticks([]); a.set_yticks([])
        index_md.append("| {} | {} | {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | {} |".format(
            name, i, T.drive[i], T.lines[i].split()[1], T.lines[i].split()[2],
            T.absrel["teacher"][i], T.absrel["base"][i], T.absrel["dist"][i], reasons[r]))
    fig.colorbar(sc, ax=axs[:, 4].tolist(), fraction=0.02, pad=0.01, label="AbsRel(distilled) - AbsRel(baseline)")
    fig.suptitle(title, fontsize=13)
    fig.savefig(os.path.join(OUT, "test_{}.png".format(name)), dpi=70, bbox_inches="tight")
    plt.close(fig)
    print("test_{}.png".format(name), ids, flush=True)


def test_figures(T):
    a_b, a_d = T.absrel["base"], T.absrel["dist"]
    diff = a_d - a_b
    sel = {}
    sel["largest_gain"] = (pick(np.argsort(diff), T.drive, 8), "largest per-image AbsRel gain from distillation")
    med = np.argsort(np.abs(diff - np.median(diff)))
    sel["typical"] = (pick(med, T.drive, 8), "change closest to the median change ({:+.4f})".format(np.median(diff)))
    sel["regression"] = (pick(np.argsort(-diff), T.drive, 8), "distilled model WORSE than baseline (largest)")
    only = np.load(ONLY_LM)
    sel["lm_only_failures"] = (pick(only[np.argsort(diff[only])], T.drive, 8, max_per_drive=2),
                               "Lite-Mono-specific failures (E15 H6, 23 images): baseline in its worst 30%, DP2-S fine")
    # teacher error copied: LiDAR pixels where DP2-S is > 1.25x off, the distilled model is off the same way, the baseline is not
    score = np.zeros(len(T.lines))
    for i in range(len(T.lines)):
        gt = T.gts[i]
        mask = B.eval_mask(gt)
        e = {k: np.log(T.scaled(i, k)[0][mask]) - np.log(gt[mask]) for k in ("teacher", "base", "dist")}
        tw = np.abs(e["teacher"]) > np.log(1.25)
        cp = tw & (np.abs(e["dist"]) > np.log(1.25)) & (np.sign(e["dist"]) == np.sign(e["teacher"])) & (np.abs(e["base"]) <= np.log(1.25))
        score[i] = cp.mean()
    sel["teacher_copied"] = (pick(np.argsort(-score), T.drive, 8),
                             "most LiDAR pixels where DP2-S is >1.25x wrong, the distilled model copies it and the baseline is right")
    drives = sorted(set(T.drive))
    rng = np.random.default_rng(0)
    one = []
    for dr in drives:
        cand = [i for i in range(len(T.lines)) if T.drive[i] == dr]
        one.append(int(rng.choice(cand)))
    half = (len(one) + 1) // 2
    sel["per_drive_a"] = (one[:half], "one random image per test drive (seed 0), drives 1-{}".format(half))
    sel["per_drive_b"] = (one[half:], "one random image per test drive (seed 0), drives {}-{}".format(half + 1, len(one)))
    for name, (ids, why) in sel.items():
        reasons = []
        for i in ids:
            if name == "teacher_copied":
                reasons.append("copied px {:.1%}".format(score[i]))
            else:
                reasons.append("dAbsRel {:+.3f}".format(diff[i]))
        test_sheet(T, ids, name, "Eigen test - {}".format(why), reasons)


def edge_figures(T):
    groups = EA.ambiguity_groups()

    def load(d):
        st = {}
        for r in csv.DictReader(open(os.path.join(d, "analysis/weights_{}".format(EP), "edges", "edges.csv"))):
            k = EA.edge_key(r)
            off = float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan
            st[k] = (r["status"], off, int(r["bg_dir"]))
        return st
    sb, sd = load(BASE), load(DIST)
    bleed = lambda s: s[0] == "located" and s[1] > 4
    within = lambda s: s[0] == "located" and abs(s[1]) <= 4
    cats = {
        "ambiguous_fixed": ([k for k in groups if groups[k] and bleed(sb[k]) and within(sd[k])], lambda k: -sb[k][1],
                            "loss-ambiguous edge: baseline bleeds into the background, distilled model within 4 px"),
        "ambiguous_still_bleeding": ([k for k in groups if groups[k] and bleed(sb[k]) and bleed(sd[k])], lambda k: -sd[k][1],
                                     "loss-ambiguous edge: BOTH still bleed > 4 px (what distillation did not fix)"),
        "other_fixed": ([k for k in groups if not groups[k] and bleed(sb[k]) and within(sd[k])], lambda k: -sb[k][1],
                        "other edge: baseline bleeds, distilled model within 4 px"),
        "distilled_worse": ([k for k in groups if within(sb[k]) and bleed(sd[k])], lambda k: -sd[k][1],
                            "baseline within 4 px, distilled model bleeds (regression)"),
    }
    for name, (keys, key_fn, why) in cats.items():
        keys = sorted(keys, key=key_fn)
        chosen, used, cnt = [], set(), Counter()
        for k in keys:
            if k[0] in used or cnt[T.drive[k[0]]] >= 1:
                continue
            chosen.append(k); used.add(k[0]); cnt[T.drive[k[0]]] += 1
            if len(chosen) == 8:
                break
        fig, axs = plt.subplots(len(chosen), 5, figsize=(22, 2.6 * len(chosen) + 0.6), squeeze=False, layout="constrained",
                                gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
        for r, (i, row, xj) in enumerate(chosen):
            rgb = T.rgb(i)
            gt = T.gts[i]
            h, w = gt.shape
            rgb = cv2.resize(rgb, (w, h))
            deps = {k: T.scaled(i, k)[0] for k in ("teacher", "base", "dist")}
            x0, x1 = int(max(0, xj - 90)), int(min(w, xj + 90))
            y0, y1 = int(max(0, row - 35)), int(min(h, row + 35))
            inv = {k: 1.0 / v for k, v in deps.items()}
            lo, hi = np.percentile(inv["base"][y0:y1, x0:x1], 2), np.percentile(inv["base"][y0:y1, x0:x1], 98)
            axs[r, 0].imshow(rgb[y0:y1, x0:x1])
            for c, k in enumerate(("teacher", "base", "dist")):
                axs[r, c + 1].imshow(norm_disp(inv[k][y0:y1, x0:x1], lo, hi), cmap="magma")
                o = "" if k == "teacher" else "  offset {}".format(
                    "{:+.0f}px".format((sb if k == "base" else sd)[(i, row, xj)][1]) if (sb if k == "base" else sd)[(i, row, xj)][0] == "located"
                    else (sb if k == "base" else sd)[(i, row, xj)][0])
                axs[r, c + 1].set_title(NAMES[c + 1] + o, fontsize=9)
            for c in range(4):
                axs[r, c].axvline(xj - x0, color="cyan", lw=0.8, ls="--")
                axs[r, c].plot([xj - x0], [row - y0], marker="v", color="cyan", ms=6)
                axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
            axs[r, 0].set_title("RGB  #{} {} (cyan = LiDAR edge)".format(i, T.drive[i]), fontsize=9)
            xs = np.arange(x0, x1)
            ax = axs[r, 4]
            for k, col in (("teacher", "tab:green"), ("base", "tab:red"), ("dist", "tab:blue")):
                ax.plot(xs, deps[k][row, x0:x1], color=col, lw=1.2, label=NAMES[["teacher", "base", "dist"].index(k) + 1])
            g = gt[max(0, row - 1):row + 2, x0:x1]
            gy, gx = np.nonzero(g > 0)
            ax.scatter(gx + x0, g[gy, gx], s=6, color="black", label="LiDAR (rows +-1)", zorder=5)
            ax.axvline(xj, color="cyan", ls="--", lw=0.8)
            ax.set_ylabel("depth [m]", fontsize=8)
            ax.tick_params(labelsize=7)
            if r == 0:
                ax.legend(fontsize=7, loc="upper left")
            index_md.append("| edge_{} | {} | {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | row {} x {:.1f}, offset base {} / distilled {} |".format(
                name, i, T.drive[i], T.lines[i].split()[1], T.lines[i].split()[2], T.absrel["teacher"][i],
                T.absrel["base"][i], T.absrel["dist"][i], row, xj, sb[(i, row, xj)][1], sd[(i, row, xj)][1]))
        fig.suptitle("{} ({} such edges of {})".format(why, len(keys), len(groups)), fontsize=12)
        fig.savefig(os.path.join(OUT, "edge_{}.png".format(name)), dpi=75, bbox_inches="tight")
        plt.close(fig)
        print("edge_{}.png".format(name), len(keys), "candidates", flush=True)


def progress_figure(T):
    eps = (4, 14, 29)
    d = {(m, e): np.load(os.path.join(run, "analysis/weights_{}/disps_eigen.npy".format(e)), mmap_mode="r")
         for m, run in (("base", BASE), ("dist", DIST)) for e in eps}
    a = {(m, e): per_image(os.path.join(run, "analysis/weights_{}".format(e)))
         for m, run in (("base", BASE), ("dist", DIST)) for e in eps}
    diff = T.absrel["dist"] - T.absrel["base"]
    ids = pick(np.argsort(diff), T.drive, 3, used=set()) + pick(np.argsort(np.abs(diff - np.median(diff))), T.drive, 2)
    fig, axs = plt.subplots(2 * len(ids), 4, figsize=(20, 2.3 * 2 * len(ids) + 0.5), squeeze=False, layout="constrained")
    for r, i in enumerate(ids):
        rgb = cv2.resize(T.rgb(i), (T.gts[i].shape[1], T.gts[i].shape[0]))
        invs = {k: 1.0 / T.scaled(i, None, v)[0] for k, v in d.items()}
        lo, hi = np.percentile(invs[("base", 29)], 2), np.percentile(invs[("base", 29)], 98)
        for j, m in enumerate(("base", "dist")):
            ax = axs[2 * r + j]
            ax[0].imshow(rgb)
            ax[0].set_title("#{} {}  {}".format(i, T.drive[i], "baseline" if m == "base" else "D-edge S"), fontsize=9)
            for c, e in enumerate(eps):
                ax[c + 1].imshow(norm_disp(invs[(m, e)], lo, hi), cmap="magma")
                ax[c + 1].set_title("{} epoch {}  AbsRel {:.3f}".format("baseline" if m == "base" else "D-edge S", e + 1, a[(m, e)][i]), fontsize=9)
            for x in ax:
                x.set_xticks([]); x.set_yticks([])
        index_md.append("| progress | {} | {} | {} | {} | {:.3f} | {:.3f} | {:.3f} | epochs 5/15/30 |".format(
            i, T.drive[i], T.lines[i].split()[1], T.lines[i].split()[2], T.absrel["teacher"][i], T.absrel["base"][i], T.absrel["dist"][i]))
    fig.suptitle("Training progress: baseline vs D-edge S at epochs 5 / 15 / 30 (same colour scale per image)", fontsize=12)
    fig.savefig(os.path.join(OUT, "progress.png"), dpi=70, bbox_inches="tight")
    plt.close(fig)
    print("progress.png", ids, flush=True)


def train_figure(n=10):
    import torch
    import networks
    from layers import teacher_edge_band
    torch.set_num_threads(2)   # leave the CPU to the training data loader
    lines = [l.strip() for l in open(os.path.join(B.LITEMONO, "splits", "eigen_zhou", "train_files.txt")) if l.strip()]
    lab = np.load(TLABEL, mmap_mode="r")
    data_path = B.read_paths_env()["KITTI_ROOT"]
    rng = np.random.default_rng(1)
    drives, rows = set(), []
    for k in rng.permutation(len(lines)):
        dr = lines[k].split()[0]
        if dr in drives:
            continue
        drives.add(dr); rows.append(int(k))
        if len(rows) == n:
            break

    def model(run):
        w = os.path.join(run, "models", "weights_{}".format(EP))
        enc = torch.load(os.path.join(w, "encoder.pth"), map_location="cpu")
        dec = torch.load(os.path.join(w, "depth.pth"), map_location="cpu")
        e = networks.LiteMono(model="lite-mono", height=enc["height"], width=enc["width"])
        dd = networks.DepthDecoder(e.num_ch_enc, scales=range(3))
        e.load_state_dict({k: v for k, v in enc.items() if k in e.state_dict()})
        dd.load_state_dict({k: v for k, v in dec.items() if k in dd.state_dict()})
        return e.eval(), dd.eval()
    nets = {"base": model(BASE), "dist": model(DIST)}
    imgs, preds, teach, bands = [], {"base": [], "dist": []}, [], []
    for k in rows:
        rgb = B.load_rgb(data_path, lines[k])
        rgb = cv2.resize(rgb, (640, 192), interpolation=cv2.INTER_AREA)
        imgs.append(rgb)
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
        with torch.no_grad():
            for m, (e, dd) in nets.items():
                preds[m].append(dd(e(x))[("disp", 0)][0, 0].numpy())
        t = torch.from_numpy(np.asarray(lab[k], dtype=np.float32))[None, None].clamp(min=0.01)
        teach.append(t[0, 0].numpy())
        bands.append(teacher_edge_band(t, 1.25, 4)[0, 0].numpy() > 0)
    cols = ["RGB (training image)", "DP2-S pseudo-label (inverse depth)", "edge band: teacher loss applied here",
            "shuffle control: band of another image", "baseline ep30 on this image", "D-edge S ep30 on this image"]
    fig, axs = plt.subplots(n, 6, figsize=(30, 1.75 * n + 0.6), squeeze=False, layout="constrained")
    for r, k in enumerate(rows):
        f, fr, s = lines[k].split()
        tint = lambda m: np.where(m[..., None], (0.45 * imgs[r] + 0.55 * np.array([255, 40, 40])).astype(np.uint8), (0.6 * imgs[r]).astype(np.uint8))
        panels = [imgs[r], norm_disp(teach[r]), tint(bands[r]), tint(bands[(r - 1) % n]),
                  norm_disp(preds["base"][r]), norm_disp(preds["dist"][r])]
        for c, p in enumerate(panels):
            axs[r, c].imshow(p, cmap="magma" if p.ndim == 2 else None)
            axs[r, c].set_xticks([]); axs[r, c].set_yticks([])
            if r == 0:
                axs[r, c].set_title(cols[c], fontsize=10)
        axs[r, 0].set_ylabel("{} f{} {}\nband {:.0%}".format(f.split("/")[1][-9:-5], fr, s, bands[r].mean()), fontsize=8)
        index_md.append("| train | row {} | {} | {} | {} | - | - | - | eigen_zhou train, band {:.1%} |".format(
            k, f.split("/")[1][-9:-5], fr, s, bands[r].mean()))
    fig.suptitle("What the teacher tells the student (eigen_zhou training images, one per drive, seed 1). "
                 "Each map normalised to its own 2-98% range; the loss itself is scale/shift invariant.", fontsize=12)
    fig.savefig(os.path.join(OUT, "train_pseudo_labels.png"), dpi=70, bbox_inches="tight")
    plt.close(fig)
    print("train_pseudo_labels.png", rows, flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    train_figure()
    T = Test()
    test_figures(T)
    edge_figures(T)
    progress_figure(T)
    md = ["# Final qualitative figures (analysis/final_figures.py)", "",
          "Models: baseline `{}` ep30, distilled `{}` ep30 (D-edge, DP2-S teacher), teacher DP2-S run on the test images. "
          "All depth maps median-scaled to LiDAR like the evaluation.".format(os.path.basename(BASE), os.path.basename(DIST)), "",
          "| figure | test idx / train row | drive | frame | side | AbsRel DP2-S | AbsRel baseline | AbsRel distilled | why picked |",
          "|---|---|---|---|---|---:|---:|---:|---|"] + index_md
    open(os.path.join(OUT, "index.md"), "w").write("\n".join(md) + "\n")
    print("done:", OUT)


if __name__ == "__main__":
    main()

"""Before / after figures by scene and object type (baseline ep30 vs D-edge S ep30, run 1 of each).

Needs outputs/scene_types/types.json (analysis/scene_types.py). The image of each type is picked by rule, not by eye:
the image whose paired AbsRel change (D-edge S run 1 - baseline run 1) is the median of its type ("typical"),
skipping images already used by an earlier type. The zoom window is the type's object (largest 2D box of that
class in the image, padded) for object types, and for scene types the 320 x 150 px window with the largest summed
LiDAR-point improvement (stated in the caption: it shows where the change is, not how often).

Output:
  reports/figures/final/fig9_scene_types.png   one typical image per type: RGB | baseline | D-edge S | AbsRel change
  reports/figures/final/fig10_scene_zoom.png   zoom of the same images: RGB / baseline / D-edge S, one column per type
  outputs/scene_types/sheet_<type>.png         best / median / worst image of each type (same 4 columns)
  outputs/scene_types/picks.md                 every image drawn, with its per-image AbsRel

Usage: .venv/bin/python analysis/scene_type_figures.py   (CPU only)
"""
import json
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_figures as F  # noqa: E402
import final_report_figures as RF  # noqa: E402  (style: fonts, spines)
B = F.B

TYPES_JSON = os.path.join(B.ROOT, "outputs/scene_types/types.json")
OUT_REP = os.path.join(B.ROOT, "reports/figures/final")
OUT_BULK = os.path.join(B.ROOT, "outputs/scene_types")
OBJ_KEYS = ("car", "ped", "cyc")
ZW, ZH = 320, 150          # zoom window for scene types (original-resolution px)
picks_md = []


def prepare(T, i):
    gt = T.gts[i]
    h, w = gt.shape
    rgb = cv2.resize(T.rgb(i), (w, h))
    deps = {k: T.scaled(i, k)[0] for k in ("base", "dist")}
    inv = {k: 1.0 / v for k, v in deps.items()}
    lo, hi = np.percentile(inv["base"], 2), np.percentile(inv["base"], 98)   # one colour scale per image
    disp = {k: F.norm_disp(v, lo, hi) for k, v in inv.items()}
    mask = B.eval_mask(gt)
    ys, xs = np.nonzero(mask)
    eb = np.abs(deps["base"][mask] - gt[mask]) / gt[mask]
    ed = np.abs(deps["dist"][mask] - gt[mask]) / gt[mask]
    return rgb, disp, (xs, ys, ed - eb)


def zoom_box(key, i, objs, pts, shape):
    H, W = shape
    if key in OBJ_KEYS:
        cand = [o for o in objs.get(str(i), []) if o["key"] == key]
        x0, y0, x1, y1 = max(cand, key=lambda o: (o["box"][2] - o["box"][0]) * (o["box"][3] - o["box"][1]))["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        bw = max(x1 - x0, 60) * 1.6
        bh = max(y1 - y0, 60) * 1.4
        bw = max(bw, bh * ZW / ZH)          # keep the zoom aspect of the scene-type windows
        bh = bw * ZH / ZW
    else:
        xs, ys, d = pts
        gain = np.zeros(shape, np.float32)
        gain[ys, xs] = -d                    # positive where D-edge S is better
        integ = cv2.integral(gain)
        best, cx, cy = -1e9, W / 2, H / 2
        for y in range(0, H - ZH, 10):
            for x in range(0, W - ZW, 10):
                s = integ[y + ZH, x + ZW] - integ[y, x + ZW] - integ[y + ZH, x] + integ[y, x]
                if s > best:
                    best, cx, cy = s, x + ZW / 2, y + ZH / 2
        bw, bh = ZW, ZH
    x0 = int(np.clip(cx - bw / 2, 0, max(W - bw, 0)))
    y0 = int(np.clip(cy - bh / 2, 0, max(H - bh, 0)))
    return x0, y0, int(min(bw, W)), int(min(bh, H))


def draw_row(axs, T, i, key, objs, name, sub):
    rgb, disp, pts = prepare(T, i)
    axs[0].imshow(rgb)
    if key in OBJ_KEYS:
        for o in objs.get(str(i), []):
            if o["key"] == key:
                x0, y0, x1, y1 = o["box"]
                axs[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", lw=1.1, ls="--"))
    axs[1].imshow(disp["base"], cmap="magma")
    axs[2].imshow(disp["dist"], cmap="magma")
    axs[1].set_title("Baseline  AbsRel {:.3f}".format(T.absrel["base"][i]), fontsize=8.5)
    axs[2].set_title("BBD (제안)  AbsRel {:.3f}".format(T.absrel["dist"][i]), fontsize=8.5)
    gray = cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    axs[3].imshow(gray, alpha=0.5)
    xs, ys, d = pts
    sc = axs[3].scatter(xs, ys, c=d, s=0.6, cmap="coolwarm", vmin=-0.2, vmax=0.2, linewidths=0)
    axs[3].set_title("LiDAR 점 AbsRel 변화 (파랑 = BBD가 나음)", fontsize=8.5)
    axs[0].set_title("{}  {}".format(name, sub), fontsize=8.5)
    RF.off(axs)
    picks_md.append("| {} | {} | {} | {} | {:.3f} | {:.3f} | {:+.3f} |".format(
        name, sub, i, T.lines[i], T.absrel["base"][i], T.absrel["dist"][i], T.absrel["dist"][i] - T.absrel["base"][i]))
    return sc, rgb, disp, pts


def by_rank(info, key, used):
    idx = np.array(info[key]["idx"])
    ch = np.array(info[key]["change_r1"])
    order = idx[np.argsort(ch, kind="stable")]   # most improved first
    m = len(order) // 2
    cand = [order[m + d] for k in range(len(order)) for d in ((k + 1) // 2 * (1 if k % 2 else -1),)
            if 0 <= m + d < len(order)]          # median, then alternately one step either side
    typical = next(int(i) for i in cand if int(i) not in used)
    return int(order[0]), typical, int(order[-1])


def main():
    os.makedirs(OUT_BULK, exist_ok=True)
    J = json.load(open(TYPES_JSON))
    types, info, objs = J["types"], J["members"], J["objects"]
    stats = {r["key"]: r for r in J["rows"]}
    T = F.Test()

    used, chosen = set(), []
    for key, name, rule in types:
        best, typ, worst = by_rank(info, key, used)
        used.add(typ)
        chosen.append((key, name, typ, (best, typ, worst)))

    # fig 9: one typical image per type
    n = len(chosen)
    fig, axs = plt.subplots(n, 4, figsize=(16, 1.27 * n + 0.5), squeeze=False, layout="constrained")
    zooms = []
    for r, (key, name, i, _) in enumerate(chosen):
        sc, rgb, disp, pts = draw_row(axs[r], T, i, key, objs, name, "(영상 {}장 중 중앙값)".format(stats[key]["n"]))
        RF.panel_label(axs[r, 0], "({})".format("abcdefghij"[r]))
        zooms.append((key, name, i, rgb, disp, zoom_box(key, i, objs, pts, rgb.shape[:2])))
    fig.colorbar(sc, ax=axs[:, 3].tolist(), fraction=0.02, pad=0.01, label="AbsRel(BBD) − AbsRel(baseline)")
    fig.savefig(os.path.join(OUT_REP, "fig9_scene_types.png"), dpi=RF.DPI, bbox_inches="tight")
    plt.close(fig)

    # fig 10: zoom of the same images
    fig, axs = plt.subplots(3, n, figsize=(2.3 * n, 3.6), squeeze=False, layout="constrained")
    for c, (key, name, i, rgb, disp, (x0, y0, w, h)) in enumerate(zooms):
        for r, im in enumerate((rgb, disp["base"], disp["dist"])):
            crop = im[y0:y0 + h, x0:x0 + w]
            axs[r, c].imshow(crop, cmap=None if r == 0 else "magma", aspect="auto")
        axs[0, c].set_title("({}) {}".format("abcdefghij"[c], name), fontsize=8.5)
    for r, s in enumerate(("입력 영상", "Baseline", "BBD")):
        axs[r, 0].set_ylabel(s, fontsize=8.5)
    RF.off(axs)
    fig.savefig(os.path.join(OUT_REP, "fig10_scene_zoom.png"), dpi=RF.DPI, bbox_inches="tight")
    plt.close(fig)

    # bulk sheets: best / median / worst of each type
    for key, name, _, (best, typ, worst) in chosen:
        fig, axs = plt.subplots(3, 4, figsize=(16, 4.4), squeeze=False, layout="constrained")
        for r, (i, s) in enumerate(((best, "개선 최대"), (typ, "중앙값"), (worst, "가장 나빠짐"))):
            sc, *_ = draw_row(axs[r], T, i, key, objs, name, s)
        fig.colorbar(sc, ax=axs[:, 3].tolist(), fraction=0.02, pad=0.01)
        fig.savefig(os.path.join(OUT_BULK, "sheet_{}.png".format(key)), dpi=110, bbox_inches="tight")
        plt.close(fig)

    md = ["# Images drawn in the scene-type figures (run 1 of each model, epoch 30)", "",
          "| type | pick | test idx | line | AbsRel baseline | AbsRel D-edge S | change |", "|---|---|---:|---|---:|---:|---:|"]
    open(os.path.join(OUT_BULK, "picks.md"), "w").write("\n".join(md + picks_md) + "\n")
    print("done")


if __name__ == "__main__":
    main()

"""Figures used by the final report (reports/final_draft.md). No new evaluation numbers.

Every depth map is a saved prediction (disps_eigen.npy) or a saved teacher label, drawn with the same median
scaling as the evaluation; every number in the charts is copied from outputs/pilots_summary.md (EXPERIMENT_LOG E8,
E14, E15 pilot tables) and outputs/final_e30_summary.md. The bulk versions with more rows are in
outputs/final_figures/ (analysis/final_figures.py); the rows here are picked from its index.md.

Output: reports/figures/final/
  fig1_method.png        training images: RGB | DP2-S pseudo-label | edge band (teacher loss) | shuffle band (control)
  fig2_pilots.png        5-epoch pilots (epoch 5): AbsRel vs bleeding / vs edge within 4 px, baseline range shaded
  fig3_epochs.png        epochs 5 / 15 / 30: baseline x2, D-edge S x2, D-shuffle S x1
  fig4_qualitative.png   Eigen test: RGB | DP2-S | baseline | D-edge S | AbsRel change at LiDAR points
  fig5_edges.png         single LiDAR edges: zoom + depth profile along the GT row
  fig6_failures.png      Eigen test images where the distilled model is worse than the baseline
  fig_overlay.png        copy of reports/figures/intermediate/fig2_overlay.png (bleeding example, intermediate report)

Usage: .venv/bin/python analysis/final_report_figures.py   (CPU only)
"""
import os
import shutil
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import final_figures as F  # noqa: E402
B = F.B

OUT = os.path.join(B.ROOT, "reports/figures/final")
DPI = 200
plt.rcParams.update({"font.family": ["Noto Sans CJK KR", "DejaVu Sans"], "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})

# categorical slots 1-3 of the dataviz reference palette; baseline is the neutral gray (it is the reference, not a series)
C_DIST, C_SELF, C_SHUF, C_BASE = "#257de0", "#f47230", "#00b894", "#8a8a8a"
INK, GRID = "#333333", "#e3e3e3"


def off(a):
    for x in np.atleast_1d(a).ravel():
        x.set_xticks([]); x.set_yticks([])


def panel_label(ax, s):
    ax.text(-0.02, 0.5, s, transform=ax.transAxes, ha="right", va="center", fontsize=9, fontweight="bold")


# ---------------------------------------------------------------- fig 1: what the teacher gives the student

def fig_method(rows=(17698, 20700, 11690)):
    import torch
    from layers import teacher_edge_band
    lines = [l.strip() for l in open(os.path.join(B.LITEMONO, "splits", "eigen_zhou", "train_files.txt")) if l.strip()]
    lab = np.load(F.TLABEL, mmap_mode="r")
    data_path = B.read_paths_env()["KITTI_ROOT"]
    imgs, teach, bands = [], [], []
    for k in rows:
        imgs.append(cv2.resize(B.load_rgb(data_path, lines[k]), (640, 192), interpolation=cv2.INTER_AREA))
        t = torch.from_numpy(np.asarray(lab[k], dtype=np.float32))[None, None].clamp(min=0.01)
        teach.append(t[0, 0].numpy())
        bands.append(teacher_edge_band(t, 1.25, 4)[0, 0].numpy() > 0)
    cols = ["입력 영상 (학습)", "DP2-S pseudo-label", "경계 띠 (BBD, distillation loss 적용)", "다른 영상의 띠 (위치 섞기 대조군)"]
    n = len(rows)
    fig, axs = plt.subplots(n, 4, figsize=(13, 1.12 * n + 0.35), squeeze=False, layout="constrained")
    for r in range(n):
        tint = lambda m: np.where(m[..., None], (0.45 * imgs[r] + 0.55 * np.array([255, 40, 40])).astype(np.uint8),
                                  (0.6 * imgs[r]).astype(np.uint8))
        panels = [imgs[r], F.norm_disp(teach[r]), tint(bands[r]), tint(bands[(r - 1) % n])]
        for c, p in enumerate(panels):
            axs[r, c].imshow(p, cmap="magma" if p.ndim == 2 else None)
            if r == 0:
                axs[r, c].set_title(cols[c], fontsize=9)
        panel_label(axs[r, 0], "({})".format("abc"[r]))
    off(axs)
    fig.savefig(os.path.join(OUT, "fig1_method.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 2: every 5-epoch pilot

PILOTS = [  # name, group, AbsRel ep5, edge within 4px ep5, bleed ep5  (outputs/pilots_summary.md)
    ("B", "self", 0.114, 19.7, 31.3), ("C", "self", 0.127, 20.5, 26.7), ("A-lite", "self", 0.116, 19.4, 32.9),
    ("A", "self", 0.116, 20.0, 27.8), ("E", "self", 0.114, 19.1, 29.5),
    ("BBD (H+)", "dist", 0.109, 34.6, 19.6), ("영상 전체 (H+)", "dist", 0.109, 29.3, 21.6),
    ("위치 섞기 (H+)", "shuf", 0.107, 27.7, 22.3), ("BBD (S)", "dist", 0.108, 35.0, 18.0),
    ("E + BBD (H+)", "dist", 0.108, 34.3, 21.3),
]
LABEL_POS = {  # (panel, name): label offset in data units, alignment (keeps the labels apart)
    ("bleed", "영상 전체 (H+)"): (0.0007, 0.45, "left"), ("bleed", "위치 섞기 (H+)"): (-0.0007, 0.0, "right"), ("bleed", "E + BBD (H+)"): (0.0007, -0.45, "left"),
    ("within", "BBD (S)"): (-0.0007, 0.45, "right"), ("within", "BBD (H+)"): (0.0007, 0.0, "left"),
    ("within", "E + BBD (H+)"): (-0.0007, -0.45, "right"),
    ("within", "B"): (0.0007, 0.35, "left"), ("within", "E"): (0.0007, -0.35, "left"),
}
BASE_RANGE = {"absrel": (0.117, 0.122), "within": (19.3, 21.7), "bleed": (25.1, 28.7)}   # 2 runs x ep4/ep5


def fig_pilots():
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    col = {"self": C_SELF, "dist": C_DIST, "shuf": C_SHUF}
    for ax, key, j, ylab in ((axs[0], "bleed", 4, "배경 쪽 번짐 (4px 이상, %) ↓"), (axs[1], "within", 3, "경계 위치 정확 (4px 이내, %) ↑")):
        x0, x1 = BASE_RANGE["absrel"]
        y0, y1 = BASE_RANGE[key]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color=C_BASE, alpha=0.18, lw=0, zorder=0))
        ax.text(x0, y1 + 0.15, "baseline 범위 (2회 × ep4·ep5)", fontsize=7.5, color="#555555", va="bottom", ha="left")
        for name, g, a, w, b in PILOTS:
            y = (b, w)[j == 3]
            ax.scatter(a, y, s=46, color=col[g], edgecolor="white", linewidth=1.5, zorder=3)
            dx, dy, ha = LABEL_POS.get((key, name), (0.0007, 0.0, "left"))
            ax.annotate(name, (a, y), xytext=(a + dx, y + dy), fontsize=7.5, color=INK, va="center", ha=ha)
        ax.set_xlabel("AbsRel (Eigen test, 5 epoch) ↓")
        ax.set_ylabel(ylab)
        ax.set_xlim(0.101, 0.130)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="", color=c, mec="white", ms=7) for c in (C_SELF, C_DIST, C_SHUF)]
    fig.legend(h, ["자기지도 안의 수정 (구조·smoothness)", "teacher 증류 (BBD, 영상 전체 대조군)", "위치 섞기 대조군"],
               fontsize=8, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(os.path.join(OUT, "fig2_pilots.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 3: epochs 5/15/30

E30 = {  # outputs/final_e30_summary.md section 1: (AbsRel, within 4px, bleed) at epochs 5, 15, 30
    ("Baseline", 1): [(0.1185, 19.3, 28.7), (0.1096, 24.6, 28.2), (0.1074, 25.4, 27.7)],
    ("Baseline", 2): [(0.1132, 21.3, 27.4), (0.1098, 24.9, 28.3), (0.1077, 24.7, 28.8)],
    ("BBD", 1): [(0.1071, 34.9, 20.7), (0.1011, 38.5, 18.4), (0.0988, 39.7, 18.7)],
    ("BBD", 2): [(0.1119, 34.8, 19.6), (0.0997, 38.0, 17.7), (0.0991, 38.6, 17.8)],
    ("위치 섞기", 1): [(0.1064, 28.8, 21.4), (0.1012, 32.1, 21.1), (0.0996, 34.2, 20.5)],
    ("자기 teacher", 1): [(0.1135, 25.7, 27.6), (0.1084, 26.8, 25.9), (0.1066, 26.2, 27.3)],   # E16, added 12-08
}


def fig_epochs():
    eps = [5, 15, 30]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
    col = {"Baseline": C_BASE, "BBD": C_DIST, "위치 섞기": C_SHUF, "자기 teacher": C_SELFT}
    titles = ["AbsRel ↓", "경계 위치 정확 (4px 이내, %) ↑", "배경 쪽 번짐 (4px 이상, %) ↓"]
    for j, ax in enumerate(axs):
        for (m, r), v in E30.items():
            ax.plot(eps, [p[j] for p in v], color=col[m], lw=2, ls="-" if r == 1 else "--",
                    marker="o", ms=5, mec="white", mew=1.2)
        ax.set_title(titles[j], fontsize=9)
        ax.set_xticks(eps)
        ax.set_xlabel("epoch")
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    h = [plt.Line2D([], [], color=C_BASE, lw=2), plt.Line2D([], [], color=C_DIST, lw=2),
         plt.Line2D([], [], color=C_SHUF, lw=2), plt.Line2D([], [], color=C_SELFT, lw=2),
         plt.Line2D([], [], color=INK, lw=1.5),
         plt.Line2D([], [], color=INK, lw=1.5, ls="--")]
    fig.legend(h, ["Baseline", "BBD (제안)", "위치 섞기 대조군 (1회)", "자기 teacher 대조군 (1회)",
                   "1회째 학습", "2회째 학습"],
               loc="outside lower center", ncol=6, fontsize=8, frameon=False)
    fig.savefig(os.path.join(OUT, "fig3_epochs.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 4 / 6: Eigen test rows

def test_rows(T, ids, name):
    n = len(ids)
    fig, axs = plt.subplots(n, 5, figsize=(16, 1.2 * n + 0.45), squeeze=False, layout="constrained")
    names = ["입력 영상", "DP2-S (teacher)", "Baseline", "BBD (제안)"]
    for r, i in enumerate(ids):
        gt = T.gts[i]
        h, w = gt.shape
        rgb = cv2.resize(T.rgb(i), (w, h))
        deps = {k: T.scaled(i, k)[0] for k in ("teacher", "base", "dist")}
        inv = {k: 1.0 / v for k, v in deps.items()}
        lo, hi = np.percentile(inv["base"], 2), np.percentile(inv["base"], 98)
        axs[r, 0].imshow(rgb)
        for c, k in enumerate(("teacher", "base", "dist")):
            axs[r, c + 1].imshow(F.norm_disp(inv[k], lo, hi), cmap="magma")
            axs[r, c + 1].set_title("{}  AbsRel {:.3f}".format(names[c + 1], T.absrel[k][i]), fontsize=8.5)
        mask = B.eval_mask(gt)
        ys, xs = np.nonzero(mask)
        eb = np.abs(deps["base"][mask] - gt[mask]) / gt[mask]
        ed = np.abs(deps["dist"][mask] - gt[mask]) / gt[mask]
        axs[r, 4].imshow(cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB), alpha=0.5)
        sc = axs[r, 4].scatter(xs, ys, c=ed - eb, s=0.6, cmap="coolwarm", vmin=-0.2, vmax=0.2, linewidths=0)
        axs[r, 4].set_title("LiDAR 점 AbsRel 변화 (파랑 = BBD가 나음)", fontsize=8.5)
        axs[r, 0].set_title("#{} (drive {})".format(i, T.drive[i]), fontsize=8.5)
        panel_label(axs[r, 0], "({})".format("abcdefgh"[r]))
    off(axs)
    fig.colorbar(sc, ax=axs[:, 4].tolist(), fraction=0.03, pad=0.01, label="AbsRel 차이 (BBD − baseline)")
    fig.savefig(os.path.join(OUT, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 5: single edges

def fig_edges(T, picks):
    import csv
    import edge_by_ambiguity as EA

    def load(d):
        st = {}
        for r in csv.DictReader(open(os.path.join(d, "analysis/weights_{}".format(F.EP), "edges", "edges.csv"))):
            o = float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan
            st[EA.edge_key(r)] = (r["status"], o)
        return st
    sb, sd = load(F.BASE), load(F.DIST)
    n = len(picks)
    fig, axs = plt.subplots(n, 5, figsize=(16, 1.75 * n + 0.5), squeeze=False, layout="constrained",
                            gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.5]})
    names = ["DP2-S (teacher)", "Baseline", "BBD (제안)"]
    for r, (i, row, xj_hint, tag) in enumerate(picks):
        key = min((k for k in sb if k[0] == i and k[1] == row), key=lambda k: abs(k[2] - xj_hint))
        xj = key[2]
        gt = T.gts[i]
        h, w = gt.shape
        rgb = cv2.resize(T.rgb(i), (w, h))
        deps = {k: T.scaled(i, k)[0] for k in ("teacher", "base", "dist")}
        x0, x1 = int(max(0, xj - 90)), int(min(w, xj + 90))
        y0, y1 = int(max(0, row - 35)), int(min(h, row + 35))
        inv = {k: 1.0 / v for k, v in deps.items()}
        lo, hi = np.percentile(inv["base"][y0:y1, x0:x1], 2), np.percentile(inv["base"][y0:y1, x0:x1], 98)
        axs[r, 0].imshow(rgb[y0:y1, x0:x1])
        axs[r, 0].set_title("#{} {}".format(i, tag), fontsize=8.5)
        for c, k in enumerate(("teacher", "base", "dist")):
            axs[r, c + 1].imshow(F.norm_disp(inv[k][y0:y1, x0:x1], lo, hi), cmap="magma")
            t = names[c]
            if k != "teacher":
                s = (sb if k == "base" else sd)[key]
                t += "  경계 {:+.0f}px".format(s[1]) if s[0] == "located" else "  ({})".format(s[0])
            axs[r, c + 1].set_title(t, fontsize=8.5)
        for c in range(4):
            axs[r, c].axvline(xj - x0, color="cyan", lw=0.8, ls="--")
        off(axs[r, :4])
        panel_label(axs[r, 0], "({})".format("abcd"[r]))
        ax = axs[r, 4]
        xs = np.arange(x0, x1)
        for k, col, lab in (("teacher", C_SHUF, "DP2-S"), ("base", C_SELF, "Baseline"), ("dist", C_DIST, "BBD")):
            ax.plot(xs, deps[k][row, x0:x1], color=col, lw=1.6, label=lab)
        g = gt[max(0, row - 1):row + 2, x0:x1]
        gy, gx = np.nonzero(g > 0)
        ax.scatter(gx + x0, g[gy, gx], s=5, color="black", label="LiDAR", zorder=5)
        ax.axvline(xj, color="cyan", ls="--", lw=0.8)
        ax.set_ylabel("깊이 (m)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, color=GRID, lw=0.5)
        if r == 0:
            ax.legend(fontsize=7, loc="best", frameon=False, ncol=2)
    axs[-1, 4].set_xlabel("영상 x 좌표 (px, 원본 해상도)", fontsize=8)
    fig.savefig(os.path.join(OUT, "fig5_edges.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- fig 8: effect decomposition (E16 + controls)

C_SELFT = "#f2a600"   # categorical slot 4: self-teacher control (E16)
ABLATION = [  # label, colour key, values at ep4 and ep5 of every run: AbsRel, within 4px, bleed
    # sources: outputs/pilots_summary.md, experiments/EXPERIMENT_LOG.md E14-E16 (5-epoch pilots, Eigen test)
    ("Baseline\n(증류 없음, 2회)", "base", [0.117, 0.122], [19.3, 21.7], [25.1, 28.7]),
    ("자기 teacher 대조군\n(같은 loss, 새 지식 없음)", "selft", [0.112, 0.113], [25.0, 25.3], [29.5, 26.7]),
    ("영상 전체 대조군 (H+)\n(DP2 지식, 띠 없음)", "dist", [0.109, 0.109], [26.2, 29.3], [20.8, 21.6]),
    ("위치 섞기 대조군 (H+, 2회)\n(DP2 지식, 틀린 위치)", "shuf", [0.107, 0.114], [26.7, 30.5], [19.2, 22.6]),
    ("BBD (H+, 2회)\n(DP2 지식, 실제 경계 띠)", "dist", [0.108, 0.113], [33.6, 34.6], [18.4, 19.6]),
    ("BBD (S)\n(최종 설정)", "dist", [0.109, 0.108], [34.6, 35.0], [19.1, 18.0]),
]


def fig_ablation():
    col = {"base": C_BASE, "selft": C_SELFT, "dist": C_DIST, "shuf": C_SHUF}
    n = len(ABLATION)
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout="constrained")
    titles = ["AbsRel ↓", "경계 위치 정확 (4px 이내, %) ↑", "배경 쪽 번짐 (4px 이상, %) ↓"]
    for j, ax in enumerate(axs):
        lo, hi = ABLATION[0][2 + j][0], ABLATION[0][2 + j][1]
        ax.axvspan(min(lo, hi), max(lo, hi), color=C_BASE, alpha=0.18, lw=0, zorder=0)
        for r, row in enumerate(ABLATION):
            y = n - 1 - r
            v = row[2 + j]
            ax.plot([min(v), max(v)], [y, y], color=col[row[1]], lw=2, solid_capstyle="round", zorder=2)
            ax.scatter(v, [y] * len(v), s=46, color=col[row[1]], edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_title(titles[j], fontsize=9)
        ax.grid(True, axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_ylim(-0.6, n - 0.4)
        if j == 0:
            ax.set_xticks([0.108, 0.112, 0.116, 0.120])
    axs[0].set_yticks(range(n))
    axs[0].set_yticklabels([row[0] for row in ABLATION][::-1], fontsize=8)
    for y in (n - 1.5, n - 2.5):   # separate: no signal / signal without knowledge / external knowledge
        for ax in axs:
            ax.axhline(y, color="#bbbbbb", lw=0.8, ls=":")
    fig.savefig(os.path.join(OUT, "fig7_ablation.png"), dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    if "--ablation" in sys.argv:   # only the decomposition figure (no test-set predictions needed)
        fig_ablation()
        return
    if "--epochs" in sys.argv:     # only the epoch-curve figure
        fig_epochs()
        return
    shutil.copy(os.path.join(B.ROOT, "reports/figures/intermediate/fig2_overlay.png"), os.path.join(OUT, "fig_overlay.png"))
    fig_pilots()
    fig_epochs()
    fig_ablation()
    fig_method()
    T = F.Test()
    test_rows(T, [302, 213, 386, 54], "fig4_qualitative.png")
    test_rows(T, [392, 188, 451], "fig6_failures.png")
    fig_edges(T, [(212, 228, 450.5, "번지던 경계를 맞춤"), (360, 223, 866.5, "손실 모호 경계를 맞춤"),
                  (603, 160, 901.0, "teacher와 함께 여전히 번짐")])
    print("done:", OUT)


if __name__ == "__main__":
    main()

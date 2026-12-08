"""Over-fitting monitor for teacher distillation: teacher loss on training images vs held-out images.

For every saved checkpoint (models/weights_<k>) of a run it computes, without augmentation, the
same teacher loss the trainer uses (vendor/Lite-Mono/layers.py distill_loss, scale-0 disparity,
teacher clamped to 1/max_depth) on two fixed image sets:
  - val_clean : the 474 eigen_zhou val images whose stereo twin is NOT in the train split
                (the other 3,950 val images are the opposite camera of a training image)
  - train_fix : 474 training images drawn once with a fixed seed
and for two masks regardless of how the run was trained: all pixels, and the teacher edge band.
A growing val_clean - train_fix gap over epochs = the student memorises per-image pseudo-labels.
Baseline runs (no distillation) go through exactly the same code as the reference.

Limitation: eigen_zhou val frames come from the same drives as train (neighbouring frames), so
val_clean is not a fully independent set; the gap is a lower bound on over-fitting.

Usage: .venv/bin/python analysis/distill_monitor.py --run outputs/<run> [--teacher dp2_h] [--dpt_* / --hires_* flags]
Output: <run>/analysis/distill_monitor.csv and .md
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402

N_SET = 474


def image_sets():
    split = os.path.join(B.LITEMONO, "splits", "eigen_zhou")
    train = [l.strip() for l in open(os.path.join(split, "train_files.txt")) if l.strip()]
    val = [l.strip() for l in open(os.path.join(split, "val_files.txt")) if l.strip()]
    tr = set(train)
    other = {"l": "r", "r": "l"}
    val_clean = [k for k, l in enumerate(val)
                 if "{} {} {}".format(*l.split()[:2], other[l.split()[2]]) not in tr]
    assert len(val_clean) == N_SET, len(val_clean)
    train_fix = sorted(np.random.default_rng(0).choice(len(train), N_SET, replace=False).tolist())
    return {"val_clean": ("val", val, val_clean), "train_fix": ("train", train, train_fix)}


def load_set(data_path, lines, rows, teacher_npy, height, width):
    import datasets
    ds = datasets.KITTIRAWDataset(data_path, lines, height, width, [0], 4, is_train=False, img_ext=".png",
                                  teacher_path=teacher_npy)
    imgs, teach = [], []
    for k in rows:
        it = ds[k]
        imgs.append(it[("color", 0, 0)])
        teach.append(it["teacher_disp"])
    return torch.stack(imgs), torch.stack(teach)


def build_model(weights, opt):
    import networks
    enc_dict = torch.load(os.path.join(weights, "encoder.pth"))
    dec_dict = torch.load(os.path.join(weights, "depth.pth"))
    encoder = networks.LiteMono(model="lite-mono", height=enc_dict["height"], width=enc_dict["width"],
                                return_stem=opt.hires_decoder)
    if opt.dpt_decoder:
        decoder = networks.DPTDepthDecoder(encoder.num_ch_enc, scales=range(3), dim=opt.dpt_dim, head_ch=opt.dpt_head_ch)
    elif opt.hires_decoder:
        decoder = networks.HiResDepthDecoder(encoder.num_ch_enc, scales=range(3), stem_ch=opt.hires_stem_ch,
                                             upsample_head=opt.hires_upsample)
    else:
        decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    encoder.load_state_dict({k: v for k, v in enc_dict.items() if k in encoder.state_dict()})
    missing = [k for k in decoder.state_dict() if k not in dec_dict or dec_dict[k].shape != decoder.state_dict()[k].shape]
    assert not missing, "decoder checkpoint does not match the structure flags: {}".format(missing[:3])
    decoder.load_state_dict({k: v for k, v in dec_dict.items() if k in decoder.state_dict()})
    return encoder.cuda().eval(), decoder.cuda().eval(), enc_dict["height"], enc_dict["width"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="outputs/<run> (contains models/weights_<k>)")
    p.add_argument("--teacher", default="dp2_h", help="folder under data/processed/teacher/")
    p.add_argument("--data_path", default=B.read_paths_env().get("KITTI_ROOT"))
    p.add_argument("--max_k", type=int, default=-1, help="only weights_<k> with k <= max_k (-1 = all)")
    p.add_argument("--max_depth", type=float, default=100.0)
    p.add_argument("--edge_ratio", type=float, default=1.25)
    p.add_argument("--band", type=int, default=4)
    p.add_argument("--hires_decoder", action="store_true")
    p.add_argument("--hires_stem_ch", type=int, default=0)
    p.add_argument("--hires_upsample", default="deconv", choices=["deconv", "subpixel"])
    p.add_argument("--dpt_decoder", action="store_true")
    p.add_argument("--dpt_dim", type=int, default=64)
    p.add_argument("--dpt_head_ch", type=int, default=32)
    opt = p.parse_args()
    from layers import distill_loss, teacher_edge_band

    run = os.path.abspath(opt.run)
    weights = sorted(glob.glob(os.path.join(run, "models", "weights_*")),
                     key=lambda w: int(re.search(r"weights_(\d+)$", w).group(1)))
    if opt.max_k >= 0:
        weights = [w for w in weights if int(re.search(r"weights_(\d+)$", w).group(1)) <= opt.max_k]
    assert weights, "no checkpoints in " + run
    troot = os.path.join(B.ROOT, "data", "processed", "teacher", opt.teacher)
    sets = image_sets()
    data = {}
    _, _, H, W = build_model(weights[0], opt)
    for name, (subset, lines, rows) in sets.items():
        meta = json.load(open(os.path.join(troot, "eigen_zhou_" + subset, "meta.json")))
        assert meta.get("complete"), "teacher labels for {} incomplete".format(subset)
        data[name] = load_set(opt.data_path, lines, rows, os.path.join(troot, "eigen_zhou_" + subset, "inv_depth.f16.npy"), H, W)
        print("loaded", name, tuple(data[name][0].shape), flush=True)

    out_rows = []
    for w in weights:
        encoder, decoder, _, _ = build_model(w, opt)
        row = {"checkpoint": os.path.basename(w)}
        with torch.no_grad():
            for name, (imgs, teach) in data.items():
                acc = {"all": [], "edge": []}
                for b in range(0, len(imgs), 16):
                    x = imgs[b:b + 16].cuda()
                    t = teach[b:b + 16].cuda().clamp(min=1.0 / opt.max_depth)
                    disp = decoder(encoder(x))[("disp", 0)]
                    masks = {"all": torch.ones_like(t), "edge": teacher_edge_band(t, opt.edge_ratio, opt.band)}
                    for mk, m in masks.items():
                        for i in range(len(x)):   # per image, then averaged: independent of batch grouping
                            acc[mk].append(distill_loss(disp[i:i + 1], t[i:i + 1], m[i:i + 1]).item())
                for mk in acc:
                    row["{}_{}".format(name, mk)] = float(np.mean(acc[mk]))
        for mk in ("all", "edge"):
            row["gap_" + mk] = row["val_clean_" + mk] - row["train_fix_" + mk]
        out_rows.append(row)
        print(row, flush=True)

    os.makedirs(os.path.join(run, "analysis"), exist_ok=True)
    base = os.path.join(run, "analysis", "distill_monitor_" + opt.teacher)
    with open(base + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        wr.writeheader()
        wr.writerows(out_rows)
    keys = [k for k in out_rows[0] if k != "checkpoint"]
    md = ["# Teacher-loss over-fitting monitor: {} (teacher {})".format(os.path.basename(run), opt.teacher), "",
          "Teacher loss (SSI L1 + gradient matching, scale 0, no augmentation), mean over 474 images per set. "
          "gap = val_clean - train_fix; a gap that grows over epochs means memorised pseudo-labels.", "",
          "| checkpoint | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    md += ["| {} | ".format(r["checkpoint"]) + " | ".join("{:.4f}".format(r[k]) for k in keys) + " |" for r in out_rows]
    open(base + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

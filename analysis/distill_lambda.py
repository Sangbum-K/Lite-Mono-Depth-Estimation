"""Fix the teacher-loss weight lambda BEFORE any distillation run (rule decided 2026-11-30, no test data).

Rule: on the trained baseline (epoch 30 depth + pose networks, i.e. the regime most of training is
spent in), over N fixed training batches with the normal training augmentation, measure the
gradient norm on the depth network (encoder + decoder) of
  g_p = original loss (photometric + smoothness, averaged over scales as in the trainer)
  g_d = teacher loss (distill_loss averaged over scales, weight 1, given region)
and set   lambda = target_ratio * median(|g_p| / |g_d|)   (target_ratio 0.5: teacher gradient half
the size of the photometric gradient). Initial-network values are also printed but not used: an
untrained student has a far larger teacher loss than in steady state.

One lambda (from region 'edge', teacher DP2-H) is used for every distillation variant, so the
variants differ only in where the teacher loss applies.

Usage: .venv/bin/python analysis/distill_lambda.py [--teacher dp2_h --region edge --batches 50]
Output: outputs/distill_lambda_<teacher>_<region>.md
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LITEMONO = os.path.join(ROOT, "vendor", "Lite-Mono")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", default="dp2_h")
    p.add_argument("--region", default="edge", choices=["all", "edge", "shuffle"])
    p.add_argument("--weights", default=os.path.join(ROOT, "outputs/20261109_baseline_unseeded/models/weights_29"))
    p.add_argument("--batches", type=int, default=50)
    p.add_argument("--target_ratio", type=float, default=0.5)
    p.add_argument("--log_dir", default=os.path.join(ROOT, "outputs", "distill_lambda_logs"))
    opt = p.parse_args()

    sys.path.insert(0, LITEMONO)
    os.chdir(LITEMONO)
    from options import LiteMonoOptions
    from trainer import Trainer
    env = dict(l.strip().split("=", 1) for l in open(os.path.join(ROOT, "configs/paths.env")) if "=" in l)
    teacher_dir = os.path.join(ROOT, "data/processed/teacher", opt.teacher, "eigen_zhou_train")

    def make(load):
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        args = ["--data_path", env["KITTI_ROOT"], "--png", "--split", "eigen_zhou", "--model", "lite-mono",
                "--height", "192", "--width", "640", "--batch_size", "12", "--num_epochs", "1",
                "--lr", "0.0001", "5e-6", "31", "0.0001", "1e-5", "31",
                "--num_workers", "4", "--val_num_workers", "0", "--log_dir", opt.log_dir, "--model_name", "lambda",
                "--distill_path", teacher_dir, "--distill_weight", "1", "--distill_region", opt.region]
        if load:
            # no --mypretrain here: the trainer loads it AFTER the checkpoint and would overwrite the encoder
            args += ["--load_weights_folder", opt.weights, "--models_to_load", "encoder", "depth", "pose_encoder", "pose"]
        else:
            args += ["--mypretrain", env["PRETRAINED_ROOT"] + "/imagenet/lite-mono-pretrain.pth"]
        return Trainer(LiteMonoOptions().parser.parse_args(args))

    results = {}
    for name, load in (("baseline ep30 (used)", True), ("initial network (reference only)", False)):
        tr = make(load)
        tr.set_train()
        params = [q for m in ("encoder", "depth") for q in tr.models[m].parameters() if q.requires_grad]
        g = torch.Generator(); g.manual_seed(0)
        loader = torch.utils.data.DataLoader(tr.train_loader.dataset, 12, shuffle=True, generator=g,
                                             num_workers=4, drop_last=True)
        ratios, lp, ld = [], [], []
        for b, inputs in enumerate(loader):
            if b == opt.batches:
                break
            # two forward passes from the same RNG state (identical drop-path), one gradient each:
            # keeps memory at the level of normal training (retain_graph needed > 11 GB at batch 12)
            cpu_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state()
            n = lambda gs: torch.sqrt(sum((x.double() ** 2).sum() for x in gs if x is not None)).item()
            norms, vals, totals = [], [], []
            for part in ("photo", "distill"):
                torch.set_rng_state(cpu_state); torch.cuda.set_rng_state(cuda_state)
                outputs, losses = tr.process_batch({k: v.clone() for k, v in inputs.items()})
                l_d = sum(losses["distill/{}".format(s)] for s in tr.opt.scales) / tr.num_scales
                l = losses["loss"] - l_d if part == "photo" else l_d   # trainer total (weight 1) = original + l_d
                norms.append(n(torch.autograd.grad(l, params, allow_unused=True)))
                vals.append(l.item()); totals.append(losses["loss"].item())
                del outputs, losses, l, l_d
            assert abs(totals[0] - totals[1]) < 1e-5 * abs(totals[0]), ("replayed forward differs", totals)
            ratios.append(norms[0] / norms[1]); lp.append(vals[0]); ld.append(vals[1])
        results[name] = (np.array(ratios), np.mean(lp), np.mean(ld))
        print(name, "median |g_p|/|g_d| = {:.4f}".format(np.median(ratios)), flush=True)
        del tr
        torch.cuda.empty_cache()

    used = results["baseline ep30 (used)"][0]
    lam = opt.target_ratio * float(np.median(used))
    md = ["# Teacher-loss weight lambda (teacher {}, region {})".format(opt.teacher, opt.region), "",
          "Rule (fixed before any distillation run): lambda = {} x median(|grad photometric| / |grad teacher|) on the depth "
          "network, baseline epoch-30 networks, {} training batches of 12 with training augmentation.".format(
              opt.target_ratio, opt.batches), "",
          "| network | median ratio | IQR | mean original loss | mean teacher loss |", "|---|---:|---:|---:|---:|"]
    for name, (r, a, b) in results.items():
        md.append("| {} | {:.4f} | {:.4f}-{:.4f} | {:.4f} | {:.4f} |".format(
            name, np.median(r), np.percentile(r, 25), np.percentile(r, 75), a, b))
    md += ["", "**lambda = {:.4g}** (rounded for the runs: {:.2g})".format(lam, lam)]
    out = os.path.join(ROOT, "outputs", "distill_lambda_{}_{}.md".format(opt.teacher, opt.region))
    open(out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

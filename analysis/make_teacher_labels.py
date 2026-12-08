"""Generate Depth Pro 2 teacher labels (pseudo-labels) for Lite-Mono distillation.

Run with the isolated env:
    third_party/.venv-dp2/bin/python analysis/make_teacher_labels.py --model depthpro2-h

- Only the training split is labelled (default eigen_zhou/train_files.txt). Test images are never
  passed through the teacher here, so the Eigen test set stays unseen by the distillation.
- Each training image (the frame/side named on its split line, i.e. frame 0 of the training sample)
  is fed to Depth Pro 2 at native KITTI resolution with the calibrated focal length, exactly as in
  analysis/run_depth_pro_2.py.
- Output = inverse depth (1/m), resized to the Lite-Mono training resolution (default 640x192) with
  cv2.INTER_AREA. Lite-Mono also resizes the full frame (no crop) to 640x192, so pixels line up.
  Horizontal flips are NOT stored: the dataloader flips the label with the same do_flip as the RGB.
- Storage: one .npy memmap, shape (N, H, W) float16, row k = line k of the split file
  (= the Dataset index). meta.json records model, DP2 commit, split sha256 and resize method;
  the trainer checks the split hash before using the labels.
- Resumable: done.npy marks finished rows; rerunning skips them.

Depth Pro 2: Hu et al., arXiv:2611.26603 (2026); code github.com/apple-aiml-research/ml-depth-pro-2
(commit aa389cb); weights under the Apple ML Research Model license (research use only). Labels and
any student trained on them are used for this course project only.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402

CAM_P = {"l": "P_rect_02:", "r": "P_rect_03:"}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def focal_table(data_path, dates):
    table = {}
    for date in dates:
        for line in open(os.path.join(data_path, date, "calib_cam_to_cam.txt")):
            for side, key in CAM_P.items():
                if line.startswith(key):
                    table[(date, side)] = float(line.split()[1])
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="depthpro2-h",
                   choices=["depthpro2-s", "depthpro2-b", "depthpro2-l", "depthpro2-h"])
    p.add_argument("--split", default="eigen_zhou")
    p.add_argument("--subset", default="train")
    p.add_argument("--height", type=int, default=192)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--out", default=None,
                   help="default: data/processed/teacher/dp2_<size>/<split>_<subset>")
    p.add_argument("--data_path", default=B.read_paths_env().get("KITTI_ROOT"))
    p.add_argument("--limit", type=int, default=0, help="only the first N rows (smoke test)")
    p.add_argument("--io_threads", type=int, default=4)
    opt = p.parse_args()

    split_file = os.path.join(B.LITEMONO, "splits", opt.split, "{}_files.txt".format(opt.subset))
    lines = [l.strip() for l in open(split_file) if l.strip()]
    n_total = len(lines)
    out = opt.out or os.path.join(B.ROOT, "data", "processed", "teacher",
                                  "dp2_" + opt.model.replace("depthpro2-", ""),
                                  "{}_{}".format(opt.split, opt.subset))
    os.makedirs(out, exist_ok=True)
    arr_path = os.path.join(out, "inv_depth.f16.npy")
    done_path = os.path.join(out, "done.npy")
    meta_path = os.path.join(out, "meta.json")

    meta = dict(
        teacher=opt.model,
        dp2_commit=subprocess.run(["git", "-C", os.path.join(B.ROOT, "third_party", "ml-depth-pro-2"),
                                   "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
        split=opt.split, subset=opt.subset,
        split_file=os.path.relpath(split_file, B.ROOT), split_sha256=sha256(split_file),
        n=n_total, shape=[n_total, opt.height, opt.width], dtype="float16",
        content="inverse depth (1/m) from Depth Pro 2 at native resolution with KITTI calibrated focal, "
                "resized with cv2.INTER_AREA; row k = line k of split_file; not flipped",
        resize="cv2.INTER_AREA",
    )
    if os.path.exists(meta_path):
        old = json.load(open(meta_path))
        for k in ("teacher", "split_sha256", "shape", "dtype", "resize"):
            assert old[k] == meta[k], "existing labels differ in {}: {} vs {}".format(k, old[k], meta[k])
        arr = np.load(arr_path, mmap_mode="r+")
        done = np.load(done_path)
    else:
        arr = np.lib.format.open_memmap(arr_path, mode="w+", dtype=np.float16,
                                        shape=(n_total, opt.height, opt.width))
        done = np.zeros(n_total, bool)
        np.save(done_path, done)
        json.dump(meta, open(meta_path, "w"), indent=2)

    todo = [k for k in range(n_total if not opt.limit else min(opt.limit, n_total)) if not done[k]]
    print("{}: {} rows, {} done, {} to do -> {}".format(opt.model, n_total, int(done.sum()), len(todo), out),
          flush=True)
    if not todo:
        return

    focal = focal_table(opt.data_path, sorted({l.split()[0].split("/")[0] for l in lines}))

    from depth_pro_2 import create_model_and_transforms
    model, transform = create_model_and_transforms(opt.model, device="cuda")

    pool = ThreadPoolExecutor(opt.io_threads)
    times = []
    t_start = time.time()
    chunk = 256
    for c0 in range(0, len(todo), chunk):
        ids = todo[c0:c0 + chunk]
        for k, rgb in zip(ids, pool.map(lambda i: B.load_rgb(opt.data_path, lines[i]), ids)):
            folder, _, side = lines[k].split()
            f_px = focal[(folder.split("/")[0], side)]
            torch.cuda.synchronize(); t0 = time.time()
            pred = model.infer(transform(rgb), f_px=f_px)
            depth = pred["depth"].float().cpu().numpy()
            torch.cuda.synchronize(); times.append(time.time() - t0)
            assert depth.shape == rgb.shape[:2], (depth.shape, rgb.shape)
            inv = 1.0 / np.clip(depth, 1e-3, 1e6)
            small = cv2.resize(inv, (opt.width, opt.height), interpolation=cv2.INTER_AREA)
            assert np.isfinite(small).all(), lines[k]
            arr[k] = small.astype(np.float16)
            done[k] = True
        arr.flush()
        np.save(done_path, done)
        n_done = c0 + len(ids)
        el = time.time() - t_start
        print("{}/{}  infer {:.3f}s/img  wall {:.3f}s/img  eta {:.0f} min".format(
            n_done, len(todo), np.median(times), el / n_done, el / n_done * (len(todo) - n_done) / 60), flush=True)

    meta = json.load(open(meta_path))
    meta["complete"] = bool(done.all())
    meta["infer_s_per_img_median"] = round(float(np.median(times)), 4)
    json.dump(meta, open(meta_path, "w"), indent=2)
    print("done: {} / {} rows complete".format(int(done.sum()), n_total))


if __name__ == "__main__":
    main()

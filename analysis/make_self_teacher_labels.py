"""Self-teacher labels for the E16 control (EXPERIMENT_LOG E16): the teacher is the baseline Lite-Mono itself.

Same file format, row order and meta.json as analysis/make_teacher_labels.py (Depth Pro 2 labels), so the
trainer's --distill_path checks and loader work unchanged. Only the content differs:
- teacher = 20261109_baseline_unseeded epoch 30 (weights_29) depth network, i.e. "no new knowledge"
- input = frame 0 of each eigen_zhou train line through the same dataset class as training
  (KITTIRAWDataset, is_train=False: no augmentation, 640x192 LANCZOS resize)
- stored value = scaled disparity of disp_to_depth(disp, 0.1, 100) (inverse depth in model units, up to scale;
  the distillation loss is scale/shift invariant and the edge band uses a depth ratio, so the unknown scale
  does not matter), float16, not flipped
Only the training split is labelled; test images never pass through here.

Usage: .venv/bin/python analysis/make_self_teacher_labels.py
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402

WEIGHTS = os.path.join(B.ROOT, "outputs/20261109_baseline_unseeded/models/weights_29")


def main():
    import torch
    from torch.utils.data import DataLoader
    import datasets
    import networks
    from layers import disp_to_depth, teacher_edge_band
    from utils import readlines

    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=WEIGHTS)
    p.add_argument("--out", default=os.path.join(B.ROOT, "data/processed/teacher/self_lm_e30/eigen_zhou_train"))
    p.add_argument("--num_workers", type=int, default=6)
    opt = p.parse_args()

    split_file = os.path.join(B.LITEMONO, "splits", "eigen_zhou", "train_files.txt")
    lines = readlines(split_file)
    enc_dict = torch.load(os.path.join(opt.weights, "encoder.pth"))
    dec_dict = torch.load(os.path.join(opt.weights, "depth.pth"))
    h, w = enc_dict["height"], enc_dict["width"]
    os.makedirs(opt.out, exist_ok=True)
    meta_path = os.path.join(opt.out, "meta.json")
    assert not os.path.exists(meta_path), "labels already exist: " + opt.out
    meta = dict(
        teacher="lite-mono-self (" + os.path.relpath(opt.weights, B.ROOT) + ")",
        split="eigen_zhou", subset="train",
        split_file=os.path.relpath(split_file, B.ROOT),
        split_sha256=hashlib.sha256(open(split_file, "rb").read()).hexdigest(),
        n=len(lines), shape=[len(lines), h, w], dtype="float16",
        content="scaled disparity (inverse depth, model units) of disp_to_depth(disp, 0.1, 100) from the baseline "
                "Lite-Mono epoch 30 on frame 0, dataset class is_train=False; row k = line k of split_file; not flipped",
        resize="dataset LANCZOS (same as training input)",
    )

    dataset = datasets.KITTIRAWDataset(B.read_paths_env()["KITTI_ROOT"], lines, h, w, [0], 4,
                                       is_train=False, img_ext=".png")
    loader = DataLoader(dataset, 16, shuffle=False, num_workers=opt.num_workers, pin_memory=True, drop_last=False)
    encoder = networks.LiteMono(model="lite-mono", height=h, width=w)
    decoder = networks.DepthDecoder(encoder.num_ch_enc, scales=range(3))
    encoder.load_state_dict({k: v for k, v in enc_dict.items() if k in encoder.state_dict()})
    decoder.load_state_dict({k: v for k, v in dec_dict.items() if k in decoder.state_dict()})
    encoder.cuda().eval()
    decoder.cuda().eval()

    arr = np.lib.format.open_memmap(os.path.join(opt.out, "inv_depth.f16.npy"), mode="w+", dtype=np.float16,
                                    shape=(len(lines), h, w))
    band_frac, k, t0 = [], 0, time.time()
    with torch.no_grad():
        for data in loader:
            disp = decoder(encoder(data[("color", 0, 0)].cuda()))[("disp", 0)]
            scaled, _ = disp_to_depth(disp, 0.1, 100.0)
            band_frac += teacher_edge_band(scaled.clamp(min=0.01), 1.25, 4).mean((1, 2, 3)).cpu().tolist()
            x = scaled[:, 0].cpu().numpy()
            assert np.isfinite(x).all()
            arr[k:k + len(x)] = x.astype(np.float16)
            k += len(x)
            if (k // 16) % 200 == 0:
                print("{}/{}  {:.0f}s".format(k, len(lines), time.time() - t0), flush=True)
    assert k == len(lines)
    arr.flush()
    np.save(os.path.join(opt.out, "done.npy"), np.ones(len(lines), bool))
    meta["complete"] = True
    meta["edge_band_fraction_mean"] = round(float(np.mean(band_frac)), 4)
    meta["seconds"] = round(time.time() - t0, 1)
    json.dump(meta, open(meta_path, "w"), indent=2)
    print("done: {} rows, edge band {:.1%} of pixels, {:.0f}s -> {}".format(k, np.mean(band_frac), time.time() - t0, opt.out))


if __name__ == "__main__":
    main()

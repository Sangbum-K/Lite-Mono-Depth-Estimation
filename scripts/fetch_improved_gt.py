"""Fetch only the KITTI improved ground truth (Uhrig et al. 2017, data_depth_annotated.zip, ~14 GB)
of the 652 Eigen-benchmark test frames, without downloading the whole archive: the zip is opened
over HTTP range requests (S3 answers 206), its central directory is read, and only the members
<split>/<drive>/proj_depth/groundtruth/image_02/<frame:010d>.png listed in
data/external/monodepth2/splits/eigen_benchmark/test_files.txt are read (a few hundred MB).

Output: data/raw/kitti_improved_gt/<drive>/<frame:010d>.png (uint16, depth = value / 256 m, 0 = no GT).

Usage: .venv/bin/python scripts/fetch_improved_gt.py [--out data/raw/kitti_improved_gt]
"""
import argparse
import io
import os
import sys
import time
import urllib.request
import zipfile

URL = "https://s3.eu-central-1.amazonaws.com/avg-kitti/data_depth_annotated.zip"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(ROOT, "data/external/monodepth2/splits/eigen_benchmark/test_files.txt")


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": "bytes={}-{}".format(self.pos, end)})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "data/raw/kitti_improved_gt"))
    opt = p.parse_args()
    want = {}
    for line in open(SPLIT):
        folder, frame, _ = line.split()
        want[(os.path.basename(folder), int(frame))] = None
    f = io.BufferedReader(HTTPRangeFile(URL), buffer_size=1 << 20)
    z = zipfile.ZipFile(f)
    for name in z.namelist():
        parts = name.split("/")
        if len(parts) == 6 and parts[2:5] == ["proj_depth", "groundtruth", "image_02"] and parts[5].endswith(".png"):
            k = (parts[1], int(parts[5][:-4]))
            if k in want:
                want[k] = name
    missing = [k for k, v in want.items() if v is None]
    print("{} frames wanted, {} found in the archive, {} missing".format(len(want), len(want) - len(missing), len(missing)), flush=True)
    for i, ((drive, frame), name) in enumerate(sorted((k, v) for k, v in want.items() if v)):
        dst = os.path.join(opt.out, drive, "{:010d}.png".format(frame))
        if os.path.exists(dst):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        data = z.read(name)
        with open(dst + ".part", "wb") as g:
            g.write(data)
        os.replace(dst + ".part", dst)
        if i % 50 == 0:
            print(i, name, len(data), flush=True)
    print("done", flush=True)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()

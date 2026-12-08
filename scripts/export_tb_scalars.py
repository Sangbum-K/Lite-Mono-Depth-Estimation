"""Export the scalar curves of a run's tensorboard logs (<run>/{train,val}/events.*) to
<run>/scalars_<mode>.csv.gz (columns: tag, step, value), so the event files, which are mostly
logged images (~0.4-0.7 GB per mode), can be deleted. Reads the TFRecord framing directly
(tensorboard itself is not installed; tensorboardX provides the Event protobuf).

Usage: .venv/bin/python scripts/export_tb_scalars.py outputs/<run> [...]
"""
import csv
import glob
import gzip
import os
import struct
import sys

from tensorboardX.proto import event_pb2


def records(path):
    with open(path, "rb") as f:
        while True:
            head = f.read(12)
            if len(head) < 12:
                return
            n = struct.unpack("<Q", head[:8])[0]
            data = f.read(n)
            f.read(4)
            if len(data) < n:
                return
            yield data


def main():
    for run in sys.argv[1:]:
        for mode in ("train", "val"):
            files = sorted(glob.glob(os.path.join(run, mode, "events.out.tfevents.*")))
            if not files:
                continue
            rows = []
            for fn in files:
                for rec in records(fn):
                    ev = event_pb2.Event.FromString(rec)
                    for v in ev.summary.value:
                        if v.WhichOneof("value") == "simple_value":
                            rows.append((v.tag, ev.step, v.simple_value))
            out = os.path.join(run, "scalars_{}.csv.gz".format(mode))
            with gzip.open(out, "wt", newline="") as f:
                w = csv.writer(f)
                w.writerow(["tag", "step", "value"])
                w.writerows(rows)
            print(out, len(rows), "scalars,", len({r[0] for r in rows}), "tags", flush=True)


if __name__ == "__main__":
    main()

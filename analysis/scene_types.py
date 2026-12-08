"""Eigen test images grouped by scene / object type, baseline vs D-edge S (30 epochs), from saved predictions.

Types are defined from data only, so anyone can rebuild them:
  object types  : KITTI raw tracklet labels (human-annotated 3D boxes; only some test drives have them).
                  An object counts if its 3D box projects into the image (<= 50 % of the 2D box cut off),
                  it lies in front of the camera, and >= 20 LiDAR points inside the 2D box have a depth
                  within the box's depth range +-1 m (i.e. it is actually seen, not hidden behind something).
  scene types   : from the LiDAR GT of the image (gt_median, frac_gt_disc columns of per_image.csv), top / bottom
                  20 % of the 697 images (the LiDAR median depth of a test image is 5.5-18.8 m, so fixed metre
                  thresholds would leave a type empty).
An image can belong to several types. Per-type numbers are means over the images of the type; the
baseline and D-edge S ranges are the two training runs. Edge outcomes use the same edges.csv rows as the
report (edge_offset.py), restricted to the images of the type (and, for object types, to edges inside
the object's 2D box whose foreground depth is within the box depth range +-1 m: the object's own contour).

Usage: .venv/bin/python analysis/scene_types.py            -> outputs/scene_types/summary.md, types.json
"""
import csv
import json
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baseline_failure_analysis as B  # noqa: E402

O = os.path.join(B.ROOT, "outputs")
OUT = os.path.join(O, "scene_types")
RUNS = {"base": ["20261109_baseline_unseeded", "20261201_baseline_e30_r2"],
        "dist": ["20261201_dedge_s_e30_r1", "20261201_dedge_s_e30_r2"]}
EP = 29
OBJ_TYPES = {"car": ({"Car", "Van", "Truck"}, 15.0),          # tracklet classes, max distance (m)
             "ped": ({"Pedestrian", "Person (sitting)"}, 25.0),
             "cyc": ({"Cyclist"}, 25.0)}
TYPES = [  # key, Korean name, short rule (for the table)
    ("car", "가까운 차량", "tracklet 차량(Car·Van·Truck) 15m 이내"),
    ("ped", "보행자", "tracklet 보행자 25m 이내"),
    ("cyc", "자전거", "tracklet 자전거 25m 이내"),
    ("near", "가까운 장면", "LiDAR 깊이 중앙값 하위 20%"),
    ("far", "먼 장면", "LiDAR 깊이 중앙값 상위 20%"),
    ("busy", "경계가 많은 장면", "깊이 경계 점 비율 상위 20%"),
    ("plain", "경계가 적은 장면", "깊이 경계 점 비율 하위 20%"),
]


def read_calib(path):
    d = {}
    for line in open(path):
        k, v = line.split(":", 1)
        try:
            d[k] = np.array([float(x) for x in v.split()])
        except ValueError:
            pass
    return d


def projection(date_dir):
    c2c = read_calib(os.path.join(date_dir, "calib_cam_to_cam.txt"))
    v2c = read_calib(os.path.join(date_dir, "calib_velo_to_cam.txt"))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = v2c["R"].reshape(3, 3), v2c["T"]
    R = np.eye(4)
    R[:3, :3] = c2c["R_rect_00"].reshape(3, 3)
    return c2c["P_rect_02"].reshape(3, 4) @ R @ T


def tracklets(xml_path):
    """{frame: [(type, l, w, h, tx, ty, tz, rz, truncation)]} in velodyne coordinates."""
    out = defaultdict(list)
    root = ET.parse(xml_path).getroot().find("tracklets")
    for it in root.findall("item"):
        typ = it.findtext("objectType")
        h, w, l = (float(it.findtext(k)) for k in ("h", "w", "l"))
        f0 = int(it.findtext("first_frame"))
        for k, p in enumerate(it.find("poses").findall("item")):
            v = {t: float(p.findtext(t)) for t in ("tx", "ty", "tz", "rz", "truncation")}
            out[f0 + k].append((typ, l, w, h, v["tx"], v["ty"], v["tz"], v["rz"], v["truncation"]))
    return out


def box_2d(obj, P, shape):
    """Projected 2D box (x0, y0, x1, y1) clipped to the image, camera depth range, kept fraction; None if behind."""
    _, l, w, h, tx, ty, tz, rz, _ = obj
    x = np.array([l, l, -l, -l, l, l, -l, -l]) / 2
    y = np.array([w, -w, -w, w, w, -w, -w, w]) / 2
    z = np.array([0, 0, 0, 0, h, h, h, h], float)
    c, s = np.cos(rz), np.sin(rz)
    pts = np.stack([c * x - s * y + tx, s * x + c * y + ty, z + tz, np.ones(8)])
    im = P @ pts
    if (im[2] < 1.0).any():
        return None
    u, v = im[0] / im[2], im[1] / im[2]
    H, W = shape
    full = (u.max() - u.min()) * (v.max() - v.min())
    x0, x1, y0, y1 = max(u.min(), 0), min(u.max(), W - 1), max(v.min(), 0), min(v.max(), H - 1)
    if x1 <= x0 or y1 <= y0 or full <= 0:
        return None
    return (x0, y0, x1, y1), (im[2].min(), im[2].max()), (x1 - x0) * (y1 - y0) / full


def visible_objects(lines, gts, root):
    """Per test image: list of dicts {key, type, dist, box, zr} of seen objects of the three object types."""
    cache, res = {}, []
    for i, line in enumerate(lines):
        folder, frame, _ = line.split()
        drive_dir = os.path.join(root, folder)
        xml = os.path.join(drive_dir, "tracklet_labels.xml")
        if not os.path.exists(xml):
            res.append(None)          # no labels for this drive
            continue
        if folder not in cache:
            cache[folder] = (tracklets(xml), projection(os.path.dirname(drive_dir)))
        tr, P = cache[folder]
        gt = gts[i]
        objs = []
        for obj in tr.get(int(frame), []):
            key = next((k for k, (cls, _) in OBJ_TYPES.items() if obj[0] in cls), None)
            if key is None:
                continue
            dist = float(np.hypot(obj[4], obj[5]))
            if dist > OBJ_TYPES[key][1]:
                continue
            b = box_2d(obj, P, gt.shape)
            if b is None or b[2] < 0.5:
                continue
            (x0, y0, x1, y1), (z0, z1), _ = b
            patch = gt[int(y0):int(y1) + 1, int(x0):int(x1) + 1]
            seen = ((patch > z0 - 1) & (patch < z1 + 1)).sum()
            if seen >= 20:
                objs.append({"key": key, "type": obj[0], "dist": dist, "box": [float(x0), float(y0), float(x1), float(y1)],
                             "zr": [float(z0), float(z1)], "n_lidar": int(seen)})
        res.append(objs)
    return res


def per_image(run):
    return list(csv.DictReader(open(os.path.join(O, run, "analysis", "weights_{}".format(EP), "per_image.csv"))))


def edges(run):
    return list(csv.DictReader(open(os.path.join(O, run, "analysis", "weights_{}".format(EP), "edges", "edges.csv"))))


def outcome(rows):
    n = len(rows)
    if n == 0:
        return np.nan, np.nan
    st = np.array([r["status"] for r in rows])
    off = np.array([float(r["offset_px"]) if r["offset_px"] not in ("", "nan") else np.nan for r in rows])
    loc = st == "located"
    return 100 * (loc & (np.abs(off) <= 4)).sum() / n, 100 * (loc & (off > 4)).sum() / n


def on_object(r, objs):
    x, y, dfg = float(r["x_jump"]), float(r["row"]), float(r["d_fg"])
    for o in objs:
        x0, y0, x1, y1 = o["box"]
        if x0 <= x <= x1 and y0 <= y <= y1 and o["zr"][0] - 1 <= dfg <= o["zr"][1] + 1:
            return True
    return False


def rng(v, f="{:.3f}"):
    v = [x for x in v if not np.isnan(x)]
    lo, hi = min(v), max(v)
    return f.format(lo) if f.format(lo) == f.format(hi) else (f + "–" + f).format(lo, hi)


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = [l.strip() for l in open(os.path.join(B.LITEMONO, "splits", "eigen", "test_files.txt")) if l.strip()]
    gts = np.load(os.path.join(B.LITEMONO, "splits", "eigen", "gt_depths.npz"),
                  fix_imports=True, encoding="latin1", allow_pickle=True)["data"]
    root = B.read_paths_env()["KITTI_ROOT"]
    objs = visible_objects(lines, gts, root)
    labelled = [i for i, o in enumerate(objs) if o is not None]

    pi = {k: [per_image(r) for r in v] for k, v in RUNS.items()}
    ab = {k: [np.array([float(r["abs_rel"]) for r in p]) for p in v] for k, v in pi.items()}
    gmed = np.array([float(r["gt_median"]) for r in pi["base"][0]])
    disc = np.array([float(r["frac_gt_disc"]) for r in pi["base"][0]])
    ed = {k: [edges(r) for r in v] for k, v in RUNS.items()}

    members = {}
    for key, _, _ in TYPES:
        if key in OBJ_TYPES:
            members[key] = [i for i in labelled if any(o["key"] == key for o in objs[i])]
    members["near"] = list(np.nonzero(gmed <= np.percentile(gmed, 20))[0])
    members["far"] = list(np.nonzero(gmed >= np.percentile(gmed, 80))[0])
    members["busy"] = list(np.nonzero(disc >= np.percentile(disc, 80))[0])
    members["plain"] = list(np.nonzero(disc <= np.percentile(disc, 20))[0])
    members = {k: [int(i) for i in v] for k, v in members.items()}

    rows, info = [], {}
    all_idx = list(range(len(lines)))
    for key, name, rule in [("all", "전체", "Eigen test 전체")] + TYPES:
        idx = all_idx if key == "all" else members[key]
        s = set(idx)
        a_b = [a[idx].mean() for a in ab["base"]]
        a_d = [a[idx].mean() for a in ab["dist"]]
        better = [100 * (d[idx] < b[idx]).mean() for b in ab["base"] for d in ab["dist"]]
        e = {k: [outcome([r for r in rr if int(r["idx"]) in s]) for rr in v] for k, v in ed.items()}
        n_edges = sum(1 for r in ed["base"][0] if int(r["idx"]) in s)
        row = {"key": key, "name": name, "rule": rule, "n": len(idx), "n_edges": n_edges,
               "absrel_base": a_b, "absrel_dist": a_d, "better_pct": better,
               "w4_base": [x[0] for x in e["base"]], "w4_dist": [x[0] for x in e["dist"]],
               "bleed_base": [x[1] for x in e["base"]], "bleed_dist": [x[1] for x in e["dist"]]}
        if key in OBJ_TYPES:
            oe = {k: [outcome([r for r in rr if int(r["idx"]) in s and on_object(r, [o for o in objs[int(r["idx"])] if o["key"] == key])])
                      for rr in v] for k, v in ed.items()}
            row["n_obj_edges"] = sum(1 for r in ed["base"][0] if int(r["idx"]) in s
                                     and on_object(r, [o for o in objs[int(r["idx"])] if o["key"] == key]))
            row.update({"obj_w4_base": [x[0] for x in oe["base"]], "obj_w4_dist": [x[0] for x in oe["dist"]],
                        "obj_bleed_base": [x[1] for x in oe["base"]], "obj_bleed_dist": [x[1] for x in oe["dist"]]})
        rows.append(row)
        # per-image paired change (run 1 pair, the predictions drawn in the figures)
        info[key] = {"idx": idx, "change_r1": [float(ab["dist"][0][i] - ab["base"][0][i]) for i in idx]}

    md = ["# Eigen test by scene / object type: baseline vs D-edge S (epoch 30)", "",
          "Ranges are the two training runs of each model. Tracklet labels exist for {} of 697 test images ({} drives).".format(
              len(labelled), len({lines[i].split()[0] for i in labelled})), "",
          "| type | rule | images | edges | AbsRel baseline | AbsRel D-edge S | images better | within 4px base | within 4px D | bleed base | bleed D |",
          "|---|---|---:|---:|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["name"], r["rule"], r["n"], r["n_edges"], rng(r["absrel_base"]), rng(r["absrel_dist"]),
            rng(r["better_pct"], "{:.0f}%"), rng(r["w4_base"], "{:.1f}%"), rng(r["w4_dist"], "{:.1f}%"),
            rng(r["bleed_base"], "{:.1f}%"), rng(r["bleed_dist"], "{:.1f}%")))
    md += ["", "## Object types: edges on the object's own contour only", "",
           "| type | object edges | within 4px base | within 4px D | bleed base | bleed D |", "|---|---:|---|---|---|---|"]
    for r in rows:
        if "n_obj_edges" in r:
            md.append("| {} | {} | {} | {} | {} | {} |".format(
                r["name"], r["n_obj_edges"], rng(r["obj_w4_base"], "{:.1f}%"), rng(r["obj_w4_dist"], "{:.1f}%"),
                rng(r["obj_bleed_base"], "{:.1f}%"), rng(r["obj_bleed_dist"], "{:.1f}%")))
    md += ["", "images better = share of images with lower AbsRel for D-edge S, over the 4 baseline x D-edge run pairs."]
    open(os.path.join(OUT, "summary.md"), "w").write("\n".join(md) + "\n")
    json.dump({"types": TYPES, "rows": rows, "members": info,
               "objects": {str(i): o for i, o in enumerate(objs) if o}}, open(os.path.join(OUT, "types.json"), "w"))
    print("\n".join(md))


if __name__ == "__main__":
    main()

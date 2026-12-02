#!/usr/bin/env python
"""Where is the exported box centre z, relative to the annotated box centre?

Matches each prediction (score >= --min-score) to the nearest same-class ground-truth box in BEV (< --max-dist m)
and reports (pred_z - gt_z) in metres and in box heights. nuScenes matches in BEV only, so a constant z offset does
not change mAP/NDS, but it matters when 3D boxes are projected into the image (shared CAM_FRONT 2D evaluation).

    python lidar/scripts/export_z_offset.py --results results_nusc.json --dataroot C:/data/nuscenes --version v1.0-mini

Result on the nuScenes mini-val exports (see paper/sections/failure_lidar.tex):
    LiDAR-only TransFusion-L: 1,902 pairs, median +0.52 box heights (+0.87 m)
    BEVFusion camera+LiDAR  : 2,090 pairs, median +0.49 box heights (+0.83 m)
i.e. the exported z is about half a box height above the annotated centre, matching the diagnostic z - h/2 shift.
Only needs numpy and the raw nuScenes JSON tables (no devkit).
"""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="results_nusc.json")
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--min-score", type=float, default=0.5)
    ap.add_argument("--max-dist", type=float, default=1.0)
    a = ap.parse_args()

    res = json.load(open(a.results))
    print("meta:", res.get("meta"))
    root = Path(a.dataroot) / a.version
    ann = json.load(open(root / "sample_annotation.json"))
    inst = {i["token"]: i for i in json.load(open(root / "instance.json"))}
    cat = {c["token"]: c["name"] for c in json.load(open(root / "category.json"))}
    by_sample = collections.defaultdict(list)
    for g in ann:
        by_sample[g["sample_token"]].append(g)

    def norm(name):                           # nuScenes category -> detection-challenge style prefix
        return name.replace("vehicle.", "").replace("human.pedestrian.", "pedestrian.")

    dz, dzh, per_cls = [], [], collections.defaultdict(list)
    for tok, preds in res["results"].items():
        gts = by_sample.get(tok, [])
        for p in preds:
            if p["detection_score"] < a.min_score:
                continue
            best, bd = None, a.max_dist
            for g in gts:
                gname = cat[inst[g["instance_token"]]["category_token"]]
                if p["detection_name"] not in norm(gname):
                    continue
                d = math.hypot(p["translation"][0] - g["translation"][0], p["translation"][1] - g["translation"][1])
                if d < bd:
                    best, bd = g, d
            if best is None:
                continue
            e = p["translation"][2] - best["translation"][2]
            dz.append(e)
            dzh.append(e / best["size"][2])
            per_cls[p["detection_name"]].append(e)
    dz, dzh = np.array(dz), np.array(dzh)
    print(f"matched pairs: {len(dz)}")
    print("pred_z - gt_z [m]  : mean %.3f  median %.3f  p10 %.3f  p90 %.3f" % (dz.mean(), np.median(dz), *np.percentile(dz, [10, 90])))
    print("(pred_z - gt_z)/h  : mean %.3f  median %.3f" % (dzh.mean(), np.median(dzh)))
    for k, v in sorted(per_cls.items()):
        print(f"  {k:12s} n={len(v):5d} median dz {np.median(v):.3f} m")


if __name__ == "__main__":
    main()

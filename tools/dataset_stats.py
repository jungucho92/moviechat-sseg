#!/usr/bin/env python3
"""
Compute dataset statistics from data/shot, data/scene and data/metadata.

Writes a machine readable data/metadata/stats.json and prints a markdown table that can
be pasted straight into the dataset card.

    python tools/dataset_stats.py
    python tools/dataset_stats.py --root . --out data/metadata/stats.json
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from pathlib import Path


def read_pairs(path: Path):
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            a, b = line.split()[:2]
            out.append((int(a), int(b)))
    return out


def describe(values):
    if not values:
        return {"n": 0}
    values = sorted(values)
    return {"n": len(values), "total": sum(values), "mean": round(st.mean(values), 2),
            "median": st.median(values), "min": values[0], "max": values[-1],
            "p10": values[max(int(len(values) * 0.10) - 1, 0)],
            "p90": values[min(int(len(values) * 0.90), len(values) - 1)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    root = args.root
    shot_dir, scene_dir = root / "data" / "shot", root / "data" / "scene"
    meta_dir = root / "data" / "metadata"
    out_path = args.out or (meta_dir / "stats.json")
    if not shot_dir.is_dir() or not scene_dir.is_dir():
        sys.exit("[fatal] data/shot and data/scene must exist (run the pipeline first)")

    ids = [ln.strip().split("/")[-1]
           for ln in (meta_dir / "video_ids.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip()]

    types = {}
    type_csv = meta_dir / "video_type.csv"
    if type_csv.is_file():
        with type_csv.open(encoding="utf-8-sig", newline="") as fh:
            types = {r["video_id"].strip(): (r.get("type") or "").strip()
                     for r in csv.DictReader(fh) if r.get("video_id")}

    fps_map = {}
    meta_csv = meta_dir / "video_meta.csv"
    if meta_csv.is_file():
        with meta_csv.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    fps_map[r["video_id"]] = float(r["fps"])
                except (KeyError, TypeError, ValueError):
                    pass

    per_video = []
    for vid in ids:
        sp, cp = shot_dir / ("%s.txt" % vid), scene_dir / ("%s.txt" % vid)
        if not (sp.is_file() and cp.is_file()):
            continue
        shots, scenes = read_pairs(sp), read_pairs(cp)
        shot_lens = [e - s + 1 for s, e in shots]
        scene_lens = [e - s + 1 for s, e in scenes]
        frames = shots[-1][1] + 1 if shots else 0
        fps = fps_map.get(vid)
        per_video.append({
            "video_id": vid, "type": types.get(vid, "unknown"),
            "num_shots": len(shots), "num_scenes": len(scenes),
            "num_frames": frames, "duration_sec": (frames / fps) if fps else None,
            "shot_lens": shot_lens, "scene_lens": scene_lens,
        })

    if not per_video:
        sys.exit("[fatal] no videos with both a shot and a scene file")

    def block(rows):
        shot_lens = [x for r in rows for x in r["shot_lens"]]
        durations = [r["duration_sec"] for r in rows if r["duration_sec"]]
        return {
            "videos": len(rows),
            "shots": sum(r["num_shots"] for r in rows),
            "scenes": sum(r["num_scenes"] for r in rows),
            "shots_per_video": describe([r["num_shots"] for r in rows]),
            "scenes_per_video": describe([r["num_scenes"] for r in rows]),
            "shots_per_scene": describe([x for r in rows for x in r["scene_lens"]]),
            "shot_length_frames": describe(shot_lens),
            "boundary_ratio": round(sum(r["num_scenes"] for r in rows)
                                    / max(sum(r["num_shots"] for r in rows), 1), 4),
            "total_hours": round(sum(durations) / 3600.0, 1) if durations else None,
        }

    stats = {"all": block(per_video)}
    for tname in ("movie", "documentary", "tvseries"):
        rows = [r for r in per_video if r["type"] == tname]
        if rows:
            stats[tname] = block(rows)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")

    print("\n### Dataset statistics\n")
    header = ["type", "videos", "shots", "scenes", "shots/video", "scenes/video",
              "shots/scene", "boundary ratio"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for key in ("all", "movie", "documentary", "tvseries"):
        if key not in stats:
            continue
        b = stats[key]
        print("| %s | %d | %d | %d | %.1f | %.1f | %.1f | %.1f%% |"
              % (key, b["videos"], b["shots"], b["scenes"],
                 b["shots_per_video"]["mean"], b["scenes_per_video"]["mean"],
                 b["shots_per_scene"]["mean"], 100 * b["boundary_ratio"]))

    a = stats["all"]
    print("\nshot length in frames: median %s, p10 %s, p90 %s, max %s"
          % (a["shot_length_frames"]["median"], a["shot_length_frames"]["p10"],
             a["shot_length_frames"]["p90"], a["shot_length_frames"]["max"]))
    print("shots per video      : median %s, min %s, max %s"
          % (a["shots_per_video"]["median"], a["shots_per_video"]["min"],
             a["shots_per_video"]["max"]))
    print("scenes per video     : median %s, min %s, max %s"
          % (a["scenes_per_video"]["median"], a["scenes_per_video"]["min"],
             a["scenes_per_video"]["max"]))
    if a["total_hours"]:
        print("total duration       : %.1f hours" % a["total_hours"])
    print("\nwritten: %s" % out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

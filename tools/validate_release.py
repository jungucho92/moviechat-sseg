#!/usr/bin/env python3
"""
Integrity check for the released annotation folder. Run this before publishing.

Checks, in order:
  1  every id in data/metadata/video_ids.txt has data/shot/<id>.txt and data/scene/<id>.txt
  2  no stray files in data/shot and data/scene
  3  shot lists are well formed: monotonic, non-overlapping frame ranges starting at 0
  4  scene lists are well formed: contiguous shot-id partition starting at shot 0
  5  ALIGNMENT: the last scene ends exactly at the last shot of the same video
  6  data/metadata/video_type.csv covers every id with a known type
  7  data/metadata/video_manifest.json ids match video_ids.txt

Nothing is written unless --write-checksums is given.

    python tools/validate_release.py
    python tools/validate_release.py --root . --write-checksums
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

KNOWN_TYPES = {"movie", "documentary", "tvseries"}


def read_pairs(path: Path):
    pairs, problems = [], []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            problems.append("line %d: expected 2 fields, got %r" % (lineno, line))
            continue
        try:
            pairs.append((int(parts[0]), int(parts[1])))
        except ValueError:
            problems.append("line %d: non-integer %r" % (lineno, line))
    return pairs, problems


def check_ranges(pairs, kind, must_start_at_zero=True):
    problems = []
    if not pairs:
        return ["%s list is empty" % kind]
    if must_start_at_zero and pairs[0][0] != 0:
        problems.append("%s list starts at %d, expected 0" % (kind, pairs[0][0]))
    for i, (start, end) in enumerate(pairs):
        if end < start:
            problems.append("%s[%d] end < start (%d < %d)" % (kind, i, end, start))
    for i, ((_s1, e1), (s2, _e2)) in enumerate(zip(pairs, pairs[1:])):
        if s2 <= e1:
            problems.append("%s[%d]/%s[%d] overlap at %d" % (kind, i, kind, i + 1, s2))
        elif s2 != e1 + 1:
            problems.append("%s[%d]/%s[%d] gap between %d and %d" % (kind, i, kind, i + 1, e1, s2))
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                    help="repository root (defaults to the parent of tools/)")
    ap.add_argument("--max-report", type=int, default=10)
    ap.add_argument("--write-checksums", action="store_true",
                    help="write data/SHA256SUMS over data/shot and data/scene")
    args = ap.parse_args()

    root = args.root
    shot_dir = root / "data" / "shot"
    scene_dir = root / "data" / "scene"
    meta_dir = root / "data" / "metadata"
    ids_file = meta_dir / "video_ids.txt"

    errors, warnings = [], []

    def err(msg):
        errors.append(msg)

    def warn(msg):
        warnings.append(msg)

    for path in (shot_dir, scene_dir, ids_file):
        if not path.exists():
            sys.exit("[fatal] missing %s" % path)

    ids = [ln.strip().split("/")[-1]
           for ln in ids_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    id_set = set(ids)
    if len(ids) != len(id_set):
        err("video_ids.txt has duplicate ids")
    print("[info] ids in video_ids.txt: %d" % len(ids))

    # ---- 1 & 2: presence and strays ------------------------------------
    shot_files = {p.stem for p in shot_dir.glob("*.txt")}
    scene_files = {p.stem for p in scene_dir.glob("*.txt")}
    for name, have in (("data/shot", shot_files), ("data/scene", scene_files)):
        missing = sorted(id_set - have)
        extra = sorted(have - id_set)
        if missing:
            err("%s is missing %d files (e.g. %s)" % (name, len(missing), ", ".join(missing[:5])))
        if extra:
            warn("%s has %d files not in video_ids.txt (e.g. %s)"
                 % (name, len(extra), ", ".join(extra[:5])))
    ignore = {"README.md", ".gitkeep"}
    strays = [p.name for p in list(shot_dir.iterdir()) + list(scene_dir.iterdir())
              if p.is_file() and p.suffix != ".txt" and p.name not in ignore]
    if strays:
        warn("non-txt files present: %s" % ", ".join(sorted(strays)[:5]))

    # ---- 3, 4, 5: per video --------------------------------------------
    n_shots_total = n_scenes_total = 0
    bad_videos = []
    for vid in ids:
        shot_txt, scene_txt = shot_dir / ("%s.txt" % vid), scene_dir / ("%s.txt" % vid)
        if not (shot_txt.is_file() and scene_txt.is_file()):
            continue
        problems = []
        shots, p1 = read_pairs(shot_txt)
        scenes, p2 = read_pairs(scene_txt)
        problems += ["shot txt " + x for x in p1] + ["scene txt " + x for x in p2]
        problems += check_ranges(shots, "shot")
        problems += check_ranges(scenes, "scene")

        if shots and scenes:
            last_scene_shot = scenes[-1][1]
            if last_scene_shot != len(shots) - 1:
                problems.append("ALIGNMENT: scenes end at shot %d but the shot list has %d "
                                "shots (last index %d)"
                                % (last_scene_shot, len(shots), len(shots) - 1))
        n_shots_total += len(shots)
        n_scenes_total += len(scenes)
        if problems:
            bad_videos.append((vid, problems))

    if bad_videos:
        err("%d videos failed structural checks" % len(bad_videos))

    # ---- 6: types --------------------------------------------------------
    type_csv = meta_dir / "video_type.csv"
    if not type_csv.is_file():
        warn("data/metadata/video_type.csv not found")
    else:
        with type_csv.open(encoding="utf-8-sig", newline="") as fh:
            type_map = {r["video_id"].strip(): (r.get("type") or "").strip()
                        for r in csv.DictReader(fh) if r.get("video_id")}
        no_type = sorted(id_set - set(type_map))
        if no_type:
            err("%d ids have no row in video_type.csv (e.g. %s)"
                % (len(no_type), ", ".join(no_type[:5])))
        unknown = sorted({t for t in type_map.values()} - KNOWN_TYPES)
        if unknown:
            warn("unexpected type values: %s" % ", ".join(unknown))
        extra_types = sorted(set(type_map) - id_set)
        if extra_types:
            warn("video_type.csv has %d ids not in the release (e.g. %s)"
                 % (len(extra_types), ", ".join(extra_types[:5])))

    # ---- 7: manifest -----------------------------------------------------
    manifest = meta_dir / "video_manifest.json"
    if not manifest.is_file():
        warn("data/metadata/video_manifest.json not found")
    else:
        rows = json.loads(manifest.read_text(encoding="utf-8"))
        man_ids = {r["id"] for r in rows}
        if man_ids != id_set:
            err("manifest ids differ from video_ids.txt (+%d / -%d)"
                % (len(man_ids - id_set), len(id_set - man_ids)))

    # ---- checksums -------------------------------------------------------
    if args.write_checksums and not errors:
        out = root / "data" / "SHA256SUMS"
        lines = []
        for sub in ("shot", "scene"):
            for p in sorted((root / "data" / sub).glob("*.txt")):
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                lines.append("%s  %s" % (digest, p.relative_to(root / "data")))
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("[ok] wrote %s (%d files)" % (out, len(lines)))

    # ---- report ----------------------------------------------------------
    print("\n" + "=" * 72)
    print("videos   %d" % len(ids))
    print("shots    %d  (avg %.1f per video)" % (n_shots_total, n_shots_total / max(len(ids), 1)))
    print("scenes   %d  (avg %.1f per video, %.1f shots per scene)"
          % (n_scenes_total, n_scenes_total / max(len(ids), 1),
             n_shots_total / max(n_scenes_total, 1)))

    if bad_videos:
        print("\nSTRUCTURAL PROBLEMS (%d videos)" % len(bad_videos))
        for vid, problems in bad_videos[:args.max_report]:
            print("  %-14s %s" % (vid, problems[0]))
            for extra in problems[1:3]:
                print("  %-14s %s" % ("", extra))
        if len(bad_videos) > args.max_report:
            print("  ... %d more" % (len(bad_videos) - args.max_report))

    if warnings:
        print("\nWARNINGS (%d)" % len(warnings))
        for w in warnings:
            print("  - %s" % w)
    if errors:
        print("\nERRORS (%d)" % len(errors))
        for e in errors:
            print("  - %s" % e)
        print("\nRESULT: NOT READY")
    else:
        print("\nRESULT: OK%s" % (" (with warnings)" if warnings else ""))
    print("=" * 72)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

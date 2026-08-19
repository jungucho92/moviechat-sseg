#!/usr/bin/env python3
"""
Build BaSSL-style anno.test.ndjson from the stripped scene labels.

Inputs
    ./scene/<video_id>.txt    scene labels from extract_scene_labels.py
                              one scene per line, inclusive SHOT ids: "<start> <end>"
    ./shot/<video_id>.txt     shot list, one shot per line, inclusive FRAME indices
                              (only used for the `length` field)
    video_type.csv            video_id,type  (movie / documentary / tvseries)

Output
    ./anno/anno.test.ndjson               --type all (default)
    ./anno/movie/anno.test.ndjson         --type movie
    ./anno/documentary/anno.test.ndjson   --type documentary
    ./anno/tvseries/anno.test.ndjson      --type tvseries

One line per shot, in the field order BaSSL reads (see kakaobrain/bassl,
`dataset/movienet.py`):

    {"video_id":"1","shot_id":"0000","num_shot":65,"boundary_label":0,
     "invideo_scene_id":0,"length":317}

    video_id          stem of the label file
    shot_id           zero padded to 4 digits, matching shot_0000_img_0.jpg
    num_shot          last shot index of the video (--num-shot count for the count instead)
    boundary_label    1 on the last shot of each scene, else 0
    invideo_scene_id  0-based scene index inside the video
    length            frames in the shot, taken from ./shot/<id>.txt (0 is clamped to 1)

`vid2idx.json` is written next to every ndjson. It maps `video_id -> int` and BaSSL's
evaluation metric loads it to group predictions per video
(`finetune/utils/metric.py`, `MovieNetMetric`), so the two files always travel together.
Pass `--no-vid2idx` to skip it.

`--with-global-ids` adds `global_video_id` / `global_scene_id` to the ndjson rows, which
BaSSL only needs for the knn validation path during pre-training.

Examples
    python make_bassl_anno.py                                   # all 1000 videos
    python make_bassl_anno.py --type movie documentary tvseries # three extra files
    python make_bassl_anno.py --type all movie documentary tvseries
    python make_bassl_anno.py --id-list moviechat1k_all_1000_ids.txt --with-global-ids
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

TYPES = ["all", "movie", "documentary", "tvseries"]


# ------------------------------------------------------------------------ io

def read_pairs(path: Path) -> list:
    """'<a> <b>' per line -> [(a, b), ...]."""
    pairs = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError("%s:%d malformed line %r" % (path.name, lineno, line))
        pairs.append((int(parts[0]), int(parts[1])))
    return pairs


def read_type_csv(path: Path) -> dict:
    mapping = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "video_id" not in reader.fieldnames:
            raise ValueError("%s must have a 'video_id' column" % path)
        key = "type" if "type" in reader.fieldnames else reader.fieldnames[1]
        for row in reader:
            vid = (row.get("video_id") or "").strip()
            if vid:
                mapping[vid] = (row.get(key) or "").strip()
    return mapping


# ------------------------------------------------------------------- per video

def build_rows(video_id: str, scenes: list, shot_lengths, args):
    """-> (rows, problem string or '')."""
    if not scenes:
        return [], "no scenes"

    last_shot = scenes[-1][1]
    n_shots_label = last_shot + 1

    if shot_lengths is not None and len(shot_lengths) < n_shots_label:
        return [], ("scene label needs %d shots but ./shot/%s.txt has %d - the scene ids "
                    "refer to a different shot segmentation"
                    % (n_shots_label, video_id, len(shot_lengths)))

    num_shot = last_shot if args.num_shot == "last-index" else n_shots_label

    rows = []
    for scene_idx, (start_shot, end_shot) in enumerate(scenes):
        for shot in range(start_shot, end_shot + 1):
            label = 1 if shot == end_shot else 0
            if shot == last_shot and args.last_shot_label is not None:
                label = args.last_shot_label
            row = {
                "video_id": video_id,
                "shot_id": str(shot).zfill(args.shot_digits),
                "num_shot": num_shot,
                "boundary_label": label,
                "invideo_scene_id": scene_idx,
            }
            if shot_lengths is not None:
                row["length"] = shot_lengths[shot]
            rows.append(row)
    return rows, ""


def shot_lengths_from(path: Path, mode: str) -> list:
    lengths = []
    for start, end in read_pairs(path):
        value = (end - start) if mode == "diff" else (end - start + 1)
        lengths.append(value if value > 0 else 1)
    return lengths


# ------------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    io_g = ap.add_argument_group("io")
    io_g.add_argument("--scene-dir", type=Path, default=REPO / "data" / "scene",
                      help="stripped scene labels from extract_scene_labels.py")
    io_g.add_argument("--shot-dir", type=Path, default=REPO / "data" / "shot",
                      help="shot lists; omit with --no-length to skip the length field")
    io_g.add_argument("--out-dir", type=Path, default=REPO / "annotations" / "bassl")
    io_g.add_argument("--out-name", default="anno.test.ndjson")
    io_g.add_argument("--type-csv", type=Path, default=REPO / "data" / "metadata" / "video_type.csv")
    io_g.add_argument("--id-list", type=Path,
                      help="restrict to these ids (a 'train/<id>' prefix is stripped)")
    io_g.add_argument("--summary", type=Path, default=Path("bassl_anno_summary.csv"))

    sel = ap.add_argument_group("selection")
    sel.add_argument("--type", nargs="+", choices=TYPES, default=["all"],
                     help="one file per given type; 'all' ignores video_type.csv")

    fmt = ap.add_argument_group("format")
    fmt.add_argument("--shot-digits", type=int, default=4)
    fmt.add_argument("--num-shot", choices=["last-index", "count"], default="last-index",
                     help="last-index reproduces the previous script (last shot id)")
    fmt.add_argument("--length-mode", choices=["diff", "count"], default="diff",
                     help="diff = end-start (previous script), count = end-start+1")
    fmt.add_argument("--no-length", action="store_true", help="drop the length field")
    fmt.add_argument("--last-shot-label", type=int, choices=[0, 1, -1], default=None,
                     help="override the label of the very last shot of each video "
                          "(default: keep 1, i.e. end of the last scene)")
    fmt.add_argument("--with-global-ids", action="store_true",
                     help="add global_video_id / global_scene_id (BaSSL knn validation)")
    fmt.add_argument("--no-vid2idx", dest="write_vid2idx", action="store_false",
                     help="skip vid2idx.json; BaSSL's MovieNetMetric needs it, so only "
                          "use this if you are not evaluating with BaSSL")
    fmt.set_defaults(write_vid2idx=True)
    fmt.add_argument("--strict", action="store_true",
                     help="abort if any video fails validation")
    args = ap.parse_args()

    if not args.scene_dir.is_dir():
        sys.exit("[fatal] scene dir not found: %s" % args.scene_dir)
    use_length = not args.no_length
    if use_length and not args.shot_dir.is_dir():
        sys.exit("[fatal] shot dir not found: %s (use --no-length to skip that field)"
                 % args.shot_dir)

    # ---- which videos ----------------------------------------------------
    if args.id_list:
        ids = [ln.strip().split("/")[-1]
               for ln in args.id_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
        scene_files, missing = [], []
        for vid in ids:
            p = args.scene_dir / ("%s.txt" % vid)
            (scene_files.append(p) if p.is_file() else missing.append(vid))
        if missing:
            print("[warn] %d ids have no scene label (e.g. %s)"
                  % (len(missing), ", ".join(missing[:5])))
    else:
        scene_files = sorted(args.scene_dir.glob("*.txt"))
    if not scene_files:
        sys.exit("[fatal] no scene label txt found in %s" % args.scene_dir)

    # ---- types -----------------------------------------------------------
    needs_types = [t for t in args.type if t != "all"]
    type_map = {}
    if needs_types:
        if not args.type_csv.is_file():
            sys.exit("[fatal] --type %s needs %s" % (" ".join(needs_types), args.type_csv))
        type_map = read_type_csv(args.type_csv)
        unknown = [p.stem for p in scene_files if p.stem not in type_map]
        if unknown:
            print("[warn] %d videos are not in %s and will be dropped from the per-type "
                  "files (e.g. %s)" % (len(unknown), args.type_csv.name, ", ".join(unknown[:5])))

    print("[info] scene labels %d from %s" % (len(scene_files), args.scene_dir))
    print("[info] shot lists   %s" % (args.shot_dir if use_length else "(length disabled)"))
    print("[info] types        %s" % ", ".join(args.type))

    # ---- build every row once -------------------------------------------
    per_video = {}
    summary = []
    for path in sorted(scene_files, key=lambda p: p.stem):
        video_id = path.stem
        info = {"video_id": video_id, "type": type_map.get(video_id, ""),
                "status": "ok", "shots": 0, "scenes": 0, "boundaries": 0, "problem": ""}
        try:
            scenes = read_pairs(path)
        except (ValueError, OSError) as exc:
            info.update(status="fail", problem="unreadable scene txt: %s" % exc)
            summary.append(info)
            continue

        lengths = None
        if use_length:
            shot_txt = args.shot_dir / ("%s.txt" % video_id)
            if not shot_txt.is_file():
                info.update(status="fail", problem="no shot txt")
                summary.append(info)
                continue
            try:
                lengths = shot_lengths_from(shot_txt, args.length_mode)
            except (ValueError, OSError) as exc:
                info.update(status="fail", problem="unreadable shot txt: %s" % exc)
                summary.append(info)
                continue

        rows, problem = build_rows(video_id, scenes, lengths, args)
        if problem:
            info.update(status="fail", problem=problem)
            summary.append(info)
            continue

        per_video[video_id] = rows
        info.update(shots=len(rows), scenes=len(scenes),
                    boundaries=sum(1 for r in rows if r["boundary_label"] == 1))
        summary.append(info)

    failed = [s for s in summary if s["status"] == "fail"]
    if failed:
        print("\n[warn] %d videos skipped:" % len(failed))
        for s in failed[:10]:
            print("   %-14s %s" % (s["video_id"], s["problem"]))
        if len(failed) > 10:
            print("   ... %d more, see %s" % (len(failed) - 10, args.summary))
        if args.strict:
            sys.exit("[fatal] --strict: aborting because %d videos failed" % len(failed))

    with args.summary.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["video_id", "type", "status", "shots",
                                                "scenes", "boundaries", "problem"])
        writer.writeheader()
        writer.writerows(summary)

    # ---- write one ndjson per requested type -----------------------------
    print()
    results = []
    for type_name in args.type:
        if type_name == "all":
            vids = [v for v in sorted(per_video)]
            out_dir = args.out_dir
        else:
            vids = [v for v in sorted(per_video) if type_map.get(v) == type_name]
            out_dir = args.out_dir / type_name
        if not vids:
            print("[warn] type '%s': no videos, nothing written" % type_name)
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / args.out_name
        vid2idx = {vid: i for i, vid in enumerate(vids)}

        n_rows = n_scenes = n_pos = 0
        scene_counter = 0
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            for vid in vids:
                base_scene = scene_counter
                local_scenes = 0
                for row in per_video[vid]:
                    out = dict(row)
                    if args.with_global_ids:
                        out["global_video_id"] = vid2idx[vid]
                        out["global_scene_id"] = base_scene + row["invideo_scene_id"]
                    fh.write(json.dumps(out, ensure_ascii=False) + "\n")
                    n_rows += 1
                    n_pos += 1 if row["boundary_label"] == 1 else 0
                    local_scenes = max(local_scenes, row["invideo_scene_id"] + 1)
                scene_counter += local_scenes
                n_scenes += local_scenes
        os.replace(tmp, out_path)

        if args.write_vid2idx:
            # BaSSL's MovieNetMetric maps video ids to ints through this file
            (out_dir / "vid2idx.json").write_text(json.dumps(vid2idx), encoding="utf-8")

        results.append((type_name, out_path, len(vids), n_rows, n_scenes, n_pos))
        print("[ok] %-12s %4d videos  %7d shots  %6d scenes  -> %s%s"
              % (type_name, len(vids), n_rows, n_scenes, out_path,
                 " (+ vid2idx.json)" if args.write_vid2idx else ""))

    print("\n" + "=" * 74)
    print("%-12s %7s %9s %8s %10s %9s" % ("type", "videos", "shots", "scenes",
                                          "boundaries", "pos rate"))
    for type_name, _path, n_vid, n_rows, n_scenes, n_pos in results:
        print("%-12s %7d %9d %8d %10d %8.1f%%"
              % (type_name, n_vid, n_rows, n_scenes, n_pos,
                 100.0 * n_pos / max(n_rows, 1)))
    if failed:
        print("\nskipped %d videos, see %s" % (len(failed), args.summary))
    print("summary      %s" % args.summary)
    print("=" * 74)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Extract scene segmentation labels: keep only scenes[].shot_id_list, drop everything else.

Input  <label-dir>/<video_id>.json   the full annotation:
           {"info": {...}, "shots": [{id,start,end,...}, ...],
            "scenes": [{"id":..., "name":..., "scene_meta":{},
                        "shot_id_list":[0,10], "start_timestamp":..., ...}, ...]}

Output <out-dir>/<video_id>.txt       one scene per line, inclusive SHOT ids:
           0 10
           11 41
           42 45

`shot_id_list` is stored as a range pair [first_shot, last_shot], not an enumeration
(e.g. [11, 41] covers 31 shots). Enumerated lists are accepted too and collapsed to
their range; a non-contiguous enumeration is reported instead of being silently
flattened.

The same "<start> <end>" convention as the shot txt files is used, so a scene label and
a shot list are read by the same parser. Note the ids refer to the shot list *inside the
label json*, which is not necessarily the same segmentation as a fresh PySceneDetect run
- use --shot-dir to compare, or --shots-out-dir to export the label's own shot list and
keep the two perfectly aligned by construction.

Examples
    python extract_scene_labels.py --label-dir ./labels --out-dir ./scene
    python extract_scene_labels.py --label-dir ./labels --out-dir ./scene \
        --shots-out-dir ./shot --meta-out ./video_meta.csv        # recommended for a release
    python extract_scene_labels.py --label-dir ./labels --out-dir ./scene --format both
    python extract_scene_labels.py --label-dir ./labels --shot-dir ./shot --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x


# --------------------------------------------------------------------- parsing

def to_range(shot_id_list):
    """[first, last] | [a,b,c,...] | [only] -> (start, end, note). Returns None on junk."""
    if not isinstance(shot_id_list, (list, tuple)) or len(shot_id_list) == 0:
        return None, None, "empty shot_id_list"
    try:
        ids = [int(x) for x in shot_id_list]
    except (TypeError, ValueError):
        return None, None, "non-integer shot_id_list"

    if len(ids) == 1:
        return ids[0], ids[0], ""
    if len(ids) == 2:
        start, end = ids
        if end < start:
            return end, start, "reversed pair"
        return start, end, ""
    # 3+ entries: an enumeration
    lo, hi = min(ids), max(ids)
    if sorted(ids) == list(range(lo, hi + 1)):
        return lo, hi, "enumerated"
    return lo, hi, "NON-CONTIGUOUS enumeration (%d ids over span %d)" % (len(ids), hi - lo + 1)


def extract(doc, video_id: str):
    """-> (scenes as [(start_shot, end_shot)], number of shots, list of notes)."""
    notes = []
    scenes_raw = doc.get("scenes")
    if scenes_raw is None:
        return None, 0, ["no 'scenes' key"]
    if not isinstance(scenes_raw, list):
        return None, 0, ["'scenes' is not a list"]

    n_shots = len(doc.get("shots") or [])
    scenes = []
    for i, sc in enumerate(scenes_raw):
        if not isinstance(sc, dict):
            notes.append("scene[%d] is not an object" % i)
            continue
        start, end, note = to_range(sc.get("shot_id_list"))
        if start is None:
            notes.append("scene[%d]: %s" % (i, note))
            continue
        if note:
            notes.append("scene[%d]: %s" % (i, note))
        scenes.append((start, end))

    scenes.sort(key=lambda s: (s[0], s[1]))
    return scenes, n_shots, notes


def validate(scenes, n_shots, video_id):
    """Sanity checks on the scene partition. -> list of problem strings."""
    problems = []
    if not scenes:
        return ["no usable scenes"]

    for start, end in scenes:
        if start < 0:
            problems.append("negative shot id %d" % start)
        if n_shots and end > n_shots - 1:
            problems.append("shot id %d beyond the %d shots in the file" % (end, n_shots))

    for (s1, e1), (s2, e2) in zip(scenes, scenes[1:]):
        if s2 <= e1:
            problems.append("overlap: [%d,%d] and [%d,%d]" % (s1, e1, s2, e2))
        elif s2 != e1 + 1:
            problems.append("gap between shot %d and %d" % (e1, s2))

    if scenes[0][0] != 0:
        problems.append("does not start at shot 0 (starts at %d)" % scenes[0][0])
    if n_shots and scenes[-1][1] != n_shots - 1:
        problems.append("does not end at the last shot (%d vs %d)" % (scenes[-1][1], n_shots - 1))
    return problems


# ---------------------------------------------------------------------- output

def write_txt(path: Path, scenes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".txt.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for start, end in scenes:
            fh.write("%d %d\n" % (start, end))
    os.replace(tmp, path)


def write_json(path: Path, video_id: str, scenes, n_shots: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"video_id": video_id, "num_shots": n_shots, "num_scenes": len(scenes),
               "scenes": [[s, e] for s, e in scenes]}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(tmp, path)


def extract_shots(doc):
    """doc['shots'] -> ([(start_frame, end_frame), ...], problems)."""
    raw = doc.get("shots")
    if not isinstance(raw, list) or not raw:
        return [], ["no usable 'shots' array"]
    shots, problems = [], []
    for i, sh in enumerate(raw):
        if not isinstance(sh, dict) or "start" not in sh or "end" not in sh:
            problems.append("shots[%d] missing start/end" % i)
            continue
        try:
            start, end = int(sh["start"]), int(sh["end"])
        except (TypeError, ValueError):
            problems.append("shots[%d] non-integer start/end" % i)
            continue
        if "id" in sh and sh["id"] != i:
            problems.append("shots[%d] has id %s (array order is used)" % (i, sh["id"]))
        if end < start:
            problems.append("shots[%d] end < start" % i)
        shots.append((start, end))
    for i, ((_s1, e1), (s2, _e2)) in enumerate(zip(shots, shots[1:])):
        if s2 != e1 + 1:
            problems.append("shots %d/%d are not contiguous (%d -> %d)" % (i, i + 1, e1, s2))
            break
    return shots, problems


def video_meta(doc, video_id: str, shots):
    info = doc.get("info") or {}
    last_frame = shots[-1][1] if shots else ""
    last_ts = 0.0
    raw = doc.get("shots") or []
    if raw and isinstance(raw[-1], dict):
        try:
            last_ts = float(raw[-1].get("end_timestamp") or 0.0)
        except (TypeError, ValueError):
            last_ts = 0.0
    fps = round((last_frame + 1) / last_ts, 3) if (last_ts > 0 and shots) else ""
    return {"video_id": video_id,
            "width": info.get("width", ""),
            "height": info.get("height", ""),
            "num_shots": len(shots),
            "num_frames": (last_frame + 1) if shots else "",
            "duration_sec": round(last_ts, 3) if last_ts else "",
            "fps": fps,
            "source_filename": info.get("filename", "")}


def read_shot_count(shot_dir: Path, video_id: str):
    txt = shot_dir / ("%s.txt" % video_id)
    if not txt.is_file():
        return None
    return sum(1 for line in txt.read_text(encoding="utf-8").splitlines() if line.strip())


# ------------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label-dir", required=True, type=Path,
                    help="folder holding the full <video_id>.json labels")
    ap.add_argument("--out-dir", type=Path, default=REPO / "data" / "scene",
                    help="where the stripped labels are written")
    ap.add_argument("--format", choices=["txt", "json", "both"], default="txt")
    ap.add_argument("--id-list", type=Path,
                    help="only these ids (a 'train/<id>' prefix is stripped)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shot-dir", type=Path,
                    help="optional: compare the label's shot count with ./shot/<id>.txt")
    ap.add_argument("--shots-out-dir", type=Path,
                    help="also export the label's own shot list as <video_id>.txt "
                         "(frame ranges); guarantees shot/scene ids stay aligned")
    ap.add_argument("--meta-out", type=Path,
                    help="also write a per-video metadata csv (w/h/fps/num_frames/...)")
    ap.add_argument("--summary", type=Path, default=Path("scene_labels_summary.csv"))
    ap.add_argument("--strict", action="store_true",
                    help="skip writing files that fail validation")
    ap.add_argument("--dry-run", action="store_true", help="validate only, write nothing")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    label_dir = args.label_dir
    if not label_dir.is_dir():
        sys.exit("[fatal] label dir not found: %s" % label_dir)

    if args.id_list:
        ids = [ln.strip().split("/")[-1]
               for ln in args.id_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
        files, missing = [], []
        for vid in ids:
            p = label_dir / ("%s.json" % vid)
            (files.append(p) if p.is_file() else missing.append(vid))
        if missing:
            print("[warn] %d ids have no label json (e.g. %s)"
                  % (len(missing), ", ".join(missing[:5])))
    else:
        files = sorted(label_dir.glob("*.json"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        sys.exit("[fatal] no label json files found in %s" % label_dir)

    print("[info] labels  %d from %s" % (len(files), label_dir))
    ext = "txt + .json" if args.format == "both" else args.format
    print("[info] output  %s/<video_id>.%s" % (args.out_dir, ext))
    if args.dry_run:
        print("[info] dry run: nothing will be written")

    rows = []
    meta_rows = []
    for path in tqdm(files, desc="labels"):
        video_id = path.stem
        row = {"video_id": video_id, "status": "ok", "scenes": 0, "shots": 0,
               "shots_in_shotdir": "", "notes": "", "problems": ""}
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            row.update(status="fail", problems="unreadable: %s" % exc.__class__.__name__)
            rows.append(row)
            continue

        # a mismatched info.filename usually means the folder was renamed, worth knowing
        info_name = ((doc.get("info") or {}).get("filename") or "").rsplit(".", 1)[0]
        if info_name and info_name != video_id:
            row["notes"] = "info.filename is '%s'" % info_name

        scenes, n_shots, notes = extract(doc, video_id)
        if scenes is None:
            row.update(status="fail", problems="; ".join(notes))
            rows.append(row)
            continue

        if args.shots_out_dir or args.meta_out:
            shot_pairs, shot_problems = extract_shots(doc)
            if shot_problems:
                notes = notes + shot_problems
            if args.meta_out:
                meta_rows.append(video_meta(doc, video_id, shot_pairs))
            if args.shots_out_dir and shot_pairs and not args.dry_run:
                write_txt(args.shots_out_dir / ("%s.txt" % video_id), shot_pairs)

        problems = validate(scenes, n_shots, video_id)
        row["scenes"] = len(scenes)
        row["shots"] = n_shots
        row["notes"] = "; ".join(x for x in ([row["notes"]] + notes) if x)
        row["problems"] = "; ".join(problems)

        if args.shot_dir:
            cnt = read_shot_count(args.shot_dir, video_id)
            row["shots_in_shotdir"] = "" if cnt is None else cnt
            if cnt is not None and n_shots and cnt != n_shots:
                row["problems"] = "; ".join(
                    x for x in [row["problems"],
                                "shot count differs from --shot-dir (%d vs %d)" % (n_shots, cnt)] if x)

        if problems:
            row["status"] = "invalid"
        if not scenes:
            row["status"] = "invalid"  # never write an empty label file
        elif not args.dry_run and not (args.strict and problems):
            out_txt = args.out_dir / ("%s.txt" % video_id)
            out_json = args.out_dir / ("%s.json" % video_id)
            target = out_txt if args.format in ("txt", "both") else out_json
            if target.exists() and not args.overwrite:
                row["status"] = "skip"
            else:
                if args.format in ("txt", "both"):
                    write_txt(out_txt, scenes)
                if args.format in ("json", "both"):
                    write_json(out_json, video_id, scenes, n_shots)
        elif args.strict and problems:
            row["status"] = "skipped-invalid"
        rows.append(row)

    with args.summary.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["video_id", "status", "scenes", "shots",
                                                "shots_in_shotdir", "notes", "problems"])
        writer.writeheader()
        writer.writerows(rows)

    if args.meta_out and meta_rows and not args.dry_run:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        with args.meta_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["video_id", "width", "height",
                                                    "num_shots", "num_frames",
                                                    "duration_sec", "fps",
                                                    "source_filename"])
            writer.writeheader()
            writer.writerows(sorted(meta_rows, key=lambda r: r["video_id"]))
        print("[ok] video metadata -> %s" % args.meta_out)
    if args.shots_out_dir and not args.dry_run:
        print("[ok] shot lists     -> %s/<video_id>.txt" % args.shots_out_dir)

    by_status = {}
    for r in rows:
        by_status.setdefault(r["status"], []).append(r)
    total_scenes = sum(r["scenes"] for r in rows)
    total_shots = sum(r["shots"] for r in rows)
    flagged = [r for r in rows if r["problems"]]

    print("\n" + "=" * 70)
    print("files       %d" % len(rows))
    for status in ("ok", "skip", "invalid", "skipped-invalid", "fail"):
        if by_status.get(status):
            print("  %-16s %d" % (status, len(by_status[status])))
    print("scenes      %d  (avg %.1f per video)" % (total_scenes, total_scenes / max(len(rows), 1)))
    print("shots       %d  (avg %.1f per video, %.1f shots per scene)"
          % (total_shots, total_shots / max(len(rows), 1),
             total_shots / max(total_scenes, 1)))
    if flagged:
        print("\nFLAGGED (%d)" % len(flagged))
        for r in flagged[:15]:
            print("  %-14s %s" % (r["video_id"], r["problems"][:110]))
        if len(flagged) > 15:
            print("  ... %d more, see %s" % (len(flagged) - 15, args.summary))
    print("\nsummary     %s" % args.summary)
    print("=" * 70)
    return 1 if by_status.get("fail") else 0


if __name__ == "__main__":
    sys.exit(main())

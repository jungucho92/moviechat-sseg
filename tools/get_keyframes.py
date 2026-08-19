#!/usr/bin/env python3
"""
Keyframe extraction only: reuse shot boundary txt files that already exist.

Stage 2 of shot_detect.py, split out for when detection has already been run (or the
shot lists came from somewhere else, e.g. TransNetV2).

    ./shot/<video_id>.txt   ->   ./240P_frames/<video_id>/shot_<idx:04d>_img_<k>.jpg

Behaviour is identical to shot_detect.py by construction: the keyframe planning and the
frame writing are imported from it, not reimplemented. Keep both files in the same
folder. PySceneDetect is not needed here, only opencv + pillow.

The shot txt format is one shot per line with inclusive frame indices:

    0 149
    150 151
    152 3480

Short shots are handled exactly as before:
    --short-shot pad       (default) exactly n images per shot, frames repeated
    --short-shot truncate  fewer images for shots shorter than n frames

Requires:  pip install opencv-python pillow tqdm

Examples
    python get_keyframes.py --shot-dir ./shot --videos-dir ./videos --frames-dir ./240P_frames
    python get_keyframes.py --resize-height 240 --workers 8
    python get_keyframes.py --id-list moviechat1k_all_1000_ids.txt --seek --workers 8
    python get_keyframes.py --audit                 # report only, write nothing
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

try:
    from shot_detect import (VIDEO_EXTS, plan_keyframes, read_shot_txt, save_keyframes)
except ImportError:
    sys.exit("[fatal] shot_detect.py must sit next to this file (its keyframe logic is "
             "imported so both scripts stay in sync)")

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kwargs):
        return x


def find_video(videos_dir: Path, video_id: str):
    for ext in VIDEO_EXTS:
        candidate = videos_dir / (video_id + ext)
        if candidate.is_file():
            return candidate
    return None


def process_one(shot_txt_str: str, args) -> dict:
    shot_txt = Path(shot_txt_str)
    video_id = shot_txt.stem
    row = {"video_id": video_id, "status": "ok", "shots": 0, "expected": 0,
           "keyframes": 0, "short_shots": 0, "missed": 0, "seconds": 0.0, "detail": ""}
    started = time.time()
    out_dir = Path(args.frames_dir) / video_id

    try:
        shots = read_shot_txt(shot_txt)
        row["shots"] = len(shots)
        if not shots:
            row["status"] = "empty"
            row["detail"] = "shot txt has no lines"
            return row

        per_shot, wanted, n_short = plan_keyframes(shots, args.num_keyframes,
                                                   args.keyframe_mode, args.short_shot)
        expected = sum(len(x) for x in per_shot)
        row["expected"] = expected
        row["short_shots"] = n_short

        have = 0
        if out_dir.is_dir():
            have = sum(1 for p in out_dir.iterdir() if p.suffix == ".jpg")

        if args.audit:
            row["keyframes"] = have
            row["status"] = "ok" if have >= expected else ("missing" if have == 0 else "incomplete")
            row["detail"] = "%d/%d images on disk" % (have, expected)
            return row

        if have >= expected and not args.overwrite:
            row["status"] = "skip"
            row["keyframes"] = have
            return row

        video_path = find_video(Path(args.videos_dir), video_id)
        if video_path is None:
            row["status"] = "novideo"
            row["detail"] = "no video file for this shot txt in %s" % args.videos_dir
            return row

        saved, missed = save_keyframes(video_path, video_id, wanted, args)
        row["keyframes"] = saved
        row["missed"] = missed
        if missed:
            row["status"] = "partial"
            row["detail"] = "%d keyframes past the last decodable frame" % missed

    except Exception as exc:
        row["status"] = "fail"
        row["detail"] = "%s: %s" % (exc.__class__.__name__, str(exc)[:200])
        if args.traceback:
            traceback.print_exc()

    row["seconds"] = round(time.time() - started, 1)
    return row


def collect_shot_files(args) -> list:
    shot_dir = Path(args.shot_dir)
    if not shot_dir.is_dir():
        sys.exit("[fatal] shot dir not found: %s" % shot_dir)

    if args.id_list:
        ids = [ln.strip().split("/")[-1]
               for ln in Path(args.id_list).read_text(encoding="utf-8").splitlines()
               if ln.strip()]
        files, missing = [], []
        for vid in ids:
            txt = shot_dir / ("%s.txt" % vid)
            (files.append(txt) if txt.is_file() else missing.append(vid))
        if missing:
            print("[warn] %d ids have no shot txt in %s (e.g. %s)"
                  % (len(missing), shot_dir, ", ".join(missing[:5])))
        return files

    return sorted(shot_dir.glob("*.txt"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    io_g = ap.add_argument_group("io")
    io_g.add_argument("--shot-dir", type=Path, default=REPO / "data" / "shot",
                      help="existing <video_id>.txt shot lists (drives the video list)")
    io_g.add_argument("--videos-dir", type=Path, default=Path("./videos"))
    io_g.add_argument("--frames-dir", type=Path, default=Path("./240P_frames"))
    io_g.add_argument("--id-list", type=Path,
                      help="only these ids (a 'train/<id>' prefix is stripped)")
    io_g.add_argument("--limit", type=int)
    io_g.add_argument("--summary", type=Path, default=Path("get_keyframes_summary.csv"))

    kf = ap.add_argument_group("keyframes (same defaults as shot_detect.py)")
    kf.add_argument("--num-keyframes", "-n", type=int, default=3)
    kf.add_argument("--keyframe-mode", choices=["segment", "interior"], default="segment")
    kf.add_argument("--short-shot", choices=["pad", "truncate"], default="pad")
    kf.add_argument("--resize-width", type=int, default=480)
    kf.add_argument("--resize-height", type=int, default=0,
                    help="wins over --resize-width (use 240 for 240p)")
    kf.add_argument("--jpeg-quality", type=int, default=95)
    kf.add_argument("--shot-digits", type=int, default=4)
    kf.add_argument("--seek", action="store_true",
                    help="seek per keyframe instead of decoding sequentially")

    run = ap.add_argument_group("run")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--audit", action="store_true",
                     help="only compare the shot lists against the images already on disk")
    run.add_argument("--traceback", action="store_true")
    args = ap.parse_args()

    shot_files = collect_shot_files(args)
    if args.limit:
        shot_files = shot_files[:args.limit]
    if not shot_files:
        sys.exit("[fatal] no shot txt files in %s" % args.shot_dir)

    size = ("h=%d" % args.resize_height) if args.resize_height else (
        ("w=%d" % args.resize_width) if args.resize_width else "original size")
    print("[info] shot lists %d from %s" % (len(shot_files), args.shot_dir))
    print("[info] videos     %s" % args.videos_dir)
    print("[info] keyframes  -> %s/<video_id>/shot_%s_img_<k>.jpg  (n=%d, %s, %s, short=%s)"
          % (args.frames_dir, "0" * args.shot_digits, args.num_keyframes,
             args.keyframe_mode, size, args.short_shot))
    if args.audit:
        print("[info] audit mode: nothing will be written")
    else:
        Path(args.frames_dir).mkdir(parents=True, exist_ok=True)

    rows = []
    started = time.time()
    if args.workers > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(process_one, str(p), args) for p in shot_files]
            for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="videos"):
                rows.append(fut.result())
                if rows[-1]["status"] in ("fail", "novideo"):
                    print("  [%s] %s  %s" % (rows[-1]["status"], rows[-1]["video_id"],
                                             rows[-1]["detail"]))
    else:
        for shot_txt in tqdm(shot_files, desc="videos"):
            row = process_one(str(shot_txt), args)
            rows.append(row)
            if row["status"] in ("fail", "novideo"):
                print("  [%s] %s  %s" % (row["status"], row["video_id"], row["detail"]))

    rows.sort(key=lambda r: r["video_id"])
    with Path(args.summary).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["video_id", "status", "shots", "expected",
                                                "keyframes", "short_shots", "missed",
                                                "seconds", "detail"])
        writer.writeheader()
        writer.writerows(rows)

    by_status = {}
    for r in rows:
        by_status.setdefault(r["status"], []).append(r)
    total_shots = sum(r["shots"] for r in rows)
    total_kf = sum(r["keyframes"] for r in rows)
    short_shots = sum(r["short_shots"] for r in rows)

    print("\n" + "=" * 68)
    print("videos      %d" % len(rows))
    for status in ("ok", "skip", "partial", "incomplete", "missing", "empty", "novideo", "fail"):
        if by_status.get(status):
            print("  %-11s %d" % (status, len(by_status[status])))
    print("shots       %d" % total_shots)
    print("keyframes   %d %s" % (total_kf, "on disk" if args.audit else "saved"))
    print("short shots %d  (< %d frames, --short-shot %s)"
          % (short_shots, args.num_keyframes, args.short_shot))
    print("elapsed     %.1f min" % ((time.time() - started) / 60))
    bad = [r for r in rows if r["status"] in ("fail", "novideo", "empty", "partial",
                                              "incomplete", "missing")]
    for r in bad[:15]:
        print("  [%s] %-14s %s" % (r["status"], r["video_id"], r["detail"]))
    if len(bad) > 15:
        print("  ... %d more, see %s" % (len(bad) - 15, args.summary))
    print("summary     %s" % args.summary)
    print("=" * 68)
    return 1 if [r for r in rows if r["status"] in ("fail", "novideo")] else 0


if __name__ == "__main__":
    sys.exit(main())

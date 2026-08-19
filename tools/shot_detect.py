#!/usr/bin/env python3
"""
Shot boundary detection + keyframe extraction for Video Scene Segmentation.

Pipeline, per video (video_id = file stem):

  1) PySceneDetect ContentDetector  ->  ./shot/<video_id>.txt
     one line per shot, inclusive frame indices:   "<start> <end>"

  2) keyframes                      ->  ./240P_frames/<video_id>/shot_<idx:04d>_img_<k>.jpg
     3 keyframes per shot by default, evenly spaced inside the shot

Train and test are not separated: point --videos-dir at the flat folder.

Short shots are handled explicitly. With n=3 keyframes, a 1-frame shot cannot give 3
distinct frames, so:
    --short-shot pad       (default) repeat frames, always exactly n images per shot
    --short-shot truncate  save only the distinct frames that exist (1 or 2 images)
Nothing raises, and the per-video summary reports how many short shots were hit.

Requires:  pip install "scenedetect[opencv]<0.8" opencv-python pillow tqdm

Examples
    python shot_detect.py --videos-dir ./videos
    python shot_detect.py --videos-dir ./videos --shot-dir ./shot --frames-dir ./240P_frames \
                          --resize-height 240 --workers 8
    python shot_detect.py --videos-dir ./videos --id-list moviechat1k_all_1000_ids.txt
    python shot_detect.py --videos-dir ./videos --only-detect
    python shot_detect.py --videos-dir ./videos --limit 3 --overwrite
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import traceback
from pathlib import Path

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".webm", ".mov", ".m4v")

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **kwargs):
        return x


# --------------------------------------------------------------- shot txt i/o

def write_shot_txt(path: Path, shots: list) -> None:
    """One shot per line, inclusive frame indices: '<start> <end>'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".txt.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for start, end in shots:
            fh.write("%d %d\n" % (start, end))
    os.replace(tmp, path)


def read_shot_txt(path: Path) -> list:
    shots = []
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError("%s:%d malformed line %r" % (path, lineno, line))
            shots.append((int(parts[0]), int(parts[1])))
    return shots


# ------------------------------------------------------------ keyframe policy

def keyframe_indices(start: int, end: int, n: int = 3, mode: str = "segment",
                     short: str = "pad") -> list:
    """Frame indices of the n keyframes of the shot [start, end] (both inclusive).

    mode="segment" (default)
        Split the shot into n equal segments and take the center of each:
            idx_i = start + int((i + 0.5) * L / n)
        For L >= n this always yields n strictly increasing, distinct frames, and it
        never returns the very first/last frame of a shot (those are the frames most
        likely to be contaminated by the transition itself).

    mode="interior"
        Reproduces the original get_images.py formula (evenly spaced interior points):
            interval = (end - start) // (n + 1);  idx_i = start + interval * (i + 1)
        Unlike the original it clamps to the shot and repairs collisions, so a short
        shot no longer collapses into n copies of `start`.

    short="pad"       keep exactly n indices, repeating frames when L < n
    short="truncate"  return only the distinct frames available (len < n)
    """
    if n <= 0:
        return []
    length = end - start + 1
    if length <= 0:
        return []

    # A shot shorter than n frames cannot host n distinct keyframes; spread whatever
    # frames exist as evenly as possible regardless of the requested mode.
    if mode == "interior" and length >= n:
        interval = (end - start) // (n + 1)
        idxs = [start + interval * (i + 1) for i in range(n)]
        idxs = [min(max(x, start), end) for x in idxs]
        if length >= n:  # repair collisions caused by interval == 0
            for i in range(1, n):
                if idxs[i] <= idxs[i - 1]:
                    idxs[i] = min(idxs[i - 1] + 1, end)
            for i in range(n - 2, -1, -1):
                if idxs[i] >= idxs[i + 1]:
                    idxs[i] = max(idxs[i + 1] - 1, start)
    else:
        idxs = [min(start + int((i + 0.5) * length / n), end) for i in range(n)]

    if short == "truncate" and length < n:
        seen = []
        for x in idxs:
            if x not in seen:
                seen.append(x)
        return seen
    return idxs


def plan_keyframes(shots: list, n: int, mode: str, short: str):
    """-> (per_shot_indices, frame -> [(shot_idx, keyframe_idx), ...], n_short_shots)."""
    per_shot = []
    wanted = {}
    n_short = 0
    for shot_idx, (start, end) in enumerate(shots):
        if end - start + 1 < n:
            n_short += 1
        idxs = keyframe_indices(start, end, n=n, mode=mode, short=short)
        per_shot.append(idxs)
        for k, frame in enumerate(idxs):
            wanted.setdefault(frame, []).append((shot_idx, k))
    return per_shot, wanted, n_short


# ------------------------------------------------------------------ detection

def detect_shots(video_path: Path, args) -> list:
    """Run ContentDetector and return inclusive (start, end) frame pairs."""
    from scenedetect import ContentDetector, SceneManager, open_video
    from scenedetect.detectors import AdaptiveDetector

    video = open_video(str(video_path))
    manager = SceneManager()
    if args.downscale > 0:
        manager.auto_downscale = False
        manager.downscale = args.downscale
    else:
        manager.auto_downscale = True

    if args.detector == "adaptive":
        manager.add_detector(AdaptiveDetector(min_scene_len=args.min_scene_len))
    else:
        manager.add_detector(ContentDetector(threshold=args.threshold,
                                             min_scene_len=args.min_scene_len))
    manager.detect_scenes(video, frame_skip=args.frame_skip, show_progress=False)

    # start_in_scene=True: a video with no detected cut still yields one full-length
    # shot instead of an empty list (the old script wrote an empty txt here).
    scenes = manager.get_scene_list(start_in_scene=True)
    shots = [(s.get_frames(), e.get_frames() - 1) for s, e in scenes]
    shots = [(s, e) for s, e in shots if e >= s]

    if not shots:
        total = 0
        try:
            total = int(video.duration.get_frames())
        except Exception:
            pass
        shots = [(0, max(total - 1, 0))]
    return shots


# ----------------------------------------------------------------- extraction

def _resize(img, args):
    h, w = img.shape[:2]
    if args.resize_height:
        if h == args.resize_height:
            return img, (w, h)
        ratio = h / float(args.resize_height)
        return img, (max(int(round(w / ratio)), 1), args.resize_height)
    if args.resize_width:
        if w == args.resize_width:
            return img, (w, h)
        ratio = w / float(args.resize_width)
        return img, (args.resize_width, max(int(round(h / ratio)), 1))
    return img, (w, h)


def save_keyframes(video_path: Path, video_id: str, wanted: dict, args) -> tuple:
    """Decode the video and write every requested keyframe. -> (saved, missed)."""
    import cv2
    from PIL import Image

    cv2.setNumThreads(1)  # workers are already parallel at the video level
    out_dir = Path(args.frames_dir) / video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("cannot open video: %s" % video_path)

    saved = 0
    try:
        targets = sorted(wanted)
        last_needed = targets[-1] if targets else -1

        def emit(frame_idx, img):
            nonlocal saved
            img, size = _resize(img, args)
            pil = Image.fromarray(img[:, :, ::-1])  # BGR -> RGB
            if size != (img.shape[1], img.shape[0]):
                pil = pil.resize(size, Image.BILINEAR)
            # one decoded frame can be the keyframe of several shots at once
            for shot_idx, k in wanted[frame_idx]:
                name = "shot_%s_img_%d.jpg" % (str(shot_idx).zfill(args.shot_digits), k)
                pil.save(out_dir / name, quality=args.jpeg_quality)
                saved += 1

        if args.seek:
            for frame_idx in targets:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, img = cap.read()
                if ok and img is not None:
                    emit(frame_idx, img)
        else:
            frame_cnt = 0
            while frame_cnt <= last_needed:
                ok, img = cap.read()
                if not ok or img is None:
                    break  # video ended earlier than the shot list claims
                if frame_cnt in wanted:
                    emit(frame_cnt, img)
                frame_cnt += 1
    finally:
        cap.release()

    expected = sum(len(v) for v in wanted.values())
    return saved, expected - saved


# ------------------------------------------------------------- per-video task

def process_video(video_path_str: str, args) -> dict:
    video_path = Path(video_path_str)
    video_id = video_path.stem
    row = {"video_id": video_id, "status": "ok", "shots": 0, "keyframes": 0,
           "short_shots": 0, "missed": 0, "seconds": 0.0, "detail": ""}
    started = time.time()
    shot_txt = Path(args.shot_dir) / ("%s.txt" % video_id)
    out_dir = Path(args.frames_dir) / video_id

    try:
        # ---- 1) shot boundary detection ----------------------------------
        if shot_txt.is_file() and not args.overwrite:
            shots = read_shot_txt(shot_txt)
            row["detail"] = "shots reused"
        else:
            shots = detect_shots(video_path, args)
            write_shot_txt(shot_txt, shots)
        row["shots"] = len(shots)

        if args.only_detect:
            row["seconds"] = round(time.time() - started, 1)
            return row

        # ---- 2) keyframes -------------------------------------------------
        per_shot, wanted, n_short = plan_keyframes(shots, args.num_keyframes,
                                                   args.keyframe_mode, args.short_shot)
        row["short_shots"] = n_short
        expected = sum(len(x) for x in per_shot)

        if not args.overwrite and out_dir.is_dir():
            have = sum(1 for p in out_dir.iterdir() if p.suffix == ".jpg")
            if have >= expected and expected > 0:
                row["status"] = "skip"
                row["keyframes"] = have
                row["seconds"] = round(time.time() - started, 1)
                return row

        saved, missed = save_keyframes(video_path, video_id, wanted, args)
        row["keyframes"] = saved
        row["missed"] = missed
        if missed:
            row["status"] = "partial"
            row["detail"] = ("%d keyframes past the last decodable frame" % missed).strip()

    except Exception as exc:
        row["status"] = "fail"
        row["detail"] = "%s: %s" % (exc.__class__.__name__, str(exc)[:200])
        if args.traceback:
            traceback.print_exc()

    row["seconds"] = round(time.time() - started, 1)
    return row


# ------------------------------------------------------------------- driver

def collect_videos(args) -> list:
    root = Path(args.videos_dir)
    if not root.is_dir():
        sys.exit("[fatal] not a directory: %s" % root)

    if args.id_list:
        ids = []
        for line in Path(args.id_list).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            ids.append(line.split("/")[-1])  # tolerates "train/<id>" / "test/<id>"
        videos, missing = [], []
        for vid in ids:
            hit = next((root / (vid + e) for e in VIDEO_EXTS if (root / (vid + e)).is_file()), None)
            (videos.append(hit) if hit else missing.append(vid))
        if missing:
            print("[warn] %d ids from --id-list not found in %s (e.g. %s)"
                  % (len(missing), root, ", ".join(missing[:5])))
        return videos

    return sorted(p for p in root.iterdir()
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTS)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    io_g = ap.add_argument_group("io")
    io_g.add_argument("--videos-dir", type=Path, default=Path("./videos"),
                      help="flat folder of videos (train and test mixed)")
    io_g.add_argument("--shot-dir", type=Path, default=Path("./shot_pyscenedetect"),
                      help="output folder for <video_id>.txt")
    io_g.add_argument("--frames-dir", type=Path, default=Path("./240P_frames"),
                      help="keyframe root; one subfolder per video_id")
    io_g.add_argument("--id-list", type=Path,
                      help="only process these ids (a 'train/<id>' prefix is stripped)")
    io_g.add_argument("--limit", type=int, help="only the first N videos")
    io_g.add_argument("--summary", type=Path, default=Path("shot_detect_summary.csv"))

    det = ap.add_argument_group("detection")
    det.add_argument("--detector", choices=["content", "adaptive"], default="content")
    det.add_argument("--threshold", type=float, default=27.0,
                     help="ContentDetector threshold (PySceneDetect default 27)")
    det.add_argument("--min-scene-len", type=int, default=15,
                     help="minimum shot length in frames")
    det.add_argument("--downscale", type=int, default=0,
                     help="fixed downscale factor for detection; 0 = auto")
    det.add_argument("--frame-skip", type=int, default=0,
                     help="skip frames while detecting (faster, less accurate)")

    kf = ap.add_argument_group("keyframes")
    kf.add_argument("--num-keyframes", "-n", type=int, default=3)
    kf.add_argument("--keyframe-mode", choices=["segment", "interior"], default="segment")
    kf.add_argument("--short-shot", choices=["pad", "truncate"], default="pad",
                    help="shots shorter than n frames: repeat frames, or save fewer")
    kf.add_argument("--resize-width", type=int, default=480,
                    help="target width, aspect kept (0 to disable)")
    kf.add_argument("--resize-height", type=int, default=0,
                    help="target height, aspect kept; wins over --resize-width (240 for 240p)")
    kf.add_argument("--jpeg-quality", type=int, default=95)
    kf.add_argument("--shot-digits", type=int, default=4,
                    help="zero padding of shot_<idx> in the filename")
    kf.add_argument("--seek", action="store_true",
                    help="seek to each keyframe instead of decoding sequentially "
                         "(much faster on long videos, slightly less exact on some codecs)")

    run = ap.add_argument_group("run")
    run.add_argument("--workers", type=int, default=1, help="videos processed in parallel")
    run.add_argument("--only-detect", action="store_true", help="stage 1 only")
    run.add_argument("--overwrite", action="store_true",
                     help="redo videos that already have outputs")
    run.add_argument("--traceback", action="store_true")
    args = ap.parse_args()

    videos = collect_videos(args)
    if args.limit:
        videos = videos[:args.limit]
    if not videos:
        sys.exit("[fatal] no videos found in %s" % args.videos_dir)

    Path(args.shot_dir).mkdir(parents=True, exist_ok=True)
    if not args.only_detect:
        Path(args.frames_dir).mkdir(parents=True, exist_ok=True)

    print("[info] videos     %d from %s" % (len(videos), args.videos_dir))
    print("[info] shots      -> %s/<video_id>.txt" % args.shot_dir)
    if not args.only_detect:
        size = ("h=%d" % args.resize_height) if args.resize_height else (
            ("w=%d" % args.resize_width) if args.resize_width else "original size")
        print("[info] keyframes  -> %s/<video_id>/shot_%s_img_<k>.jpg  (n=%d, %s, %s)"
              % (args.frames_dir, "0" * args.shot_digits, args.num_keyframes,
                 args.keyframe_mode, size))
    print("[info] detector   %s(threshold=%.1f, min_scene_len=%d)"
          % (args.detector, args.threshold, args.min_scene_len))

    rows = []
    started = time.time()
    if args.workers > 1:
        import concurrent.futures as cf
        with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_video, str(v), args): v for v in videos}
            for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="videos"):
                rows.append(fut.result())
                if rows[-1]["status"] == "fail":
                    print("  [fail] %s  %s" % (rows[-1]["video_id"], rows[-1]["detail"]))
    else:
        for video in tqdm(videos, desc="videos"):
            row = process_video(str(video), args)
            rows.append(row)
            if row["status"] == "fail":
                print("  [fail] %s  %s" % (row["video_id"], row["detail"]))

    rows.sort(key=lambda r: r["video_id"])
    with Path(args.summary).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["video_id", "status", "shots", "keyframes",
                                                "short_shots", "missed", "seconds", "detail"])
        writer.writeheader()
        writer.writerows(rows)

    ok = [r for r in rows if r["status"] in ("ok", "skip")]
    failed = [r for r in rows if r["status"] == "fail"]
    partial = [r for r in rows if r["status"] == "partial"]
    total_shots = sum(r["shots"] for r in rows)
    total_kf = sum(r["keyframes"] for r in rows)
    short_shots = sum(r["short_shots"] for r in rows)

    print("\n" + "=" * 68)
    print("videos      %d ok, %d partial, %d failed" % (len(ok), len(partial), len(failed)))
    print("shots       %d  (avg %.1f per video)"
          % (total_shots, total_shots / max(len(rows), 1)))
    print("keyframes   %d saved" % total_kf)
    print("short shots %d  (< %d frames, handled with --short-shot %s)"
          % (short_shots, args.num_keyframes, args.short_shot))
    print("elapsed     %.1f min" % ((time.time() - started) / 60))
    for r in (failed + partial)[:15]:
        print("  [%s] %-14s %s" % (r["status"], r["video_id"], r["detail"]))
    if len(failed) + len(partial) > 15:
        print("  ... see %s" % args.summary)
    print("summary     %s" % args.summary)
    print("=" * 68)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Verify a flat directory of MovieChat-1K videos (train + test mixed) against a manifest.

Manifest: moviechat1k_manifest_1000.json  (830 train + 170 test = 1000 clips)
    split, id, filename, repo, repo_path, size, sha256, json, json_id, gt, url, info

Filenames are unique across train and test (checked: no exact and no case-insensitive
collisions), so a single flat directory is safe.

Check levels, cheap -> expensive:
    exists   file is present in --dir
    size     byte size matches the Hub          (default, catches truncated downloads)
    sha256   content hash matches git-lfs oid   (~137 GB of reads; use --workers)
    ffprobe  file decodes, and w/h/fps/frames match the annotation JSON when known

Notes on sha256
    The test repo is public so its hashes ship inside the manifest.
    The train repo is gated, so the Hub masks its LFS hashes for anonymous callers and
    the manifest carries null. Fill them in once, with your own token:
        python verify_moviechat1k.py --refresh-hashes --token hf_xxx
    (or export HF_TOKEN). Without that, train falls back to size-only and is reported
    as "skipped" under --check sha256.

Examples
    python verify_moviechat1k.py --dir /data/moviechat
    python verify_moviechat1k.py --dir /data/moviechat --ids moviechat1k_all_1000_ids.txt
    python verify_moviechat1k.py --dir /data/moviechat --check sha256 --workers 8 --resume
    python verify_moviechat1k.py --dir /data/moviechat --check ffprobe --json-dir /data/moviechat_json

Exit code 0 only when every selected clip passes.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CHECK_LEVELS = ["exists", "size", "sha256", "ffprobe"]
VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".webm", ".mov")
HASH_RE = 64  # length of a hex sha256

REPO_VIDEO_DIR = {
    "Enxin/MovieChat-1K_train": "raw_videos",
    "Enxin/MovieChat-1K-test": "videos",
}


# ------------------------------------------------------------------ manifest io

def load_manifest(path: Path) -> list:
    try:
        with path.open(encoding="utf-8") as fh:
            rows = json.load(fh)
    except FileNotFoundError:
        sys.exit("[fatal] manifest not found: %s\n        pass one with --manifest" % path)
    except json.JSONDecodeError as exc:
        sys.exit("[fatal] manifest is not valid json: %s" % exc)
    if not isinstance(rows, list) or not rows:
        sys.exit("[fatal] manifest is empty or malformed: %s" % path)
    missing = {"split", "id", "filename", "size"} - set(rows[0])
    if missing:
        sys.exit("[fatal] manifest rows missing keys: %s" % sorted(missing))
    return rows


def save_manifest(rows: list, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    tmp.replace(path)


# ------------------------------------------------------------- hash refreshing

def hub_tree(repo: str, subdir: str, token: str | None) -> list:
    """List one directory of a dataset repo with LFS metadata, following pagination."""
    out = []
    url = ("https://huggingface.co/api/datasets/%s/tree/main/%s?expand=true&limit=100"
           % (repo, subdir))
    while url:
        req = urllib.request.Request(url, headers={"User-Agent": "moviechat-verify"})
        if token:
            req.add_header("Authorization", "Bearer %s" % token)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                out.extend(json.loads(resp.read().decode("utf-8")))
                link = resp.headers.get("Link") or ""
        except urllib.error.HTTPError as exc:
            sys.exit("[fatal] Hub returned %s for %s\n        %s"
                     % (exc.code, repo,
                        "gated repo: accept the terms and use a token with access"
                        if exc.code in (401, 403) else exc.reason))
        url = None
        if 'rel="next"' in link:
            start = link.find("<") + 1
            end = link.find(">", start)
            if start > 0 and end > start:
                url = link[start:end]
    return out


def refresh_hashes(manifest_path: Path, token: str | None) -> int:
    rows = load_manifest(manifest_path)
    by_repo_path = {(r["repo"], r["repo_path"]): r for r in rows}
    filled = masked = 0
    for repo, subdir in REPO_VIDEO_DIR.items():
        print("[info] fetching hashes: %s/%s" % (repo, subdir), flush=True)
        for entry in hub_tree(repo, subdir, token):
            if entry.get("type") != "file":
                continue
            row = by_repo_path.get((repo, entry["path"]))
            if row is None:
                continue
            oid = ((entry.get("lfs") or {}).get("oid") or "").strip()
            if len(oid) == HASH_RE and all(c in "0123456789abcdef" for c in oid):
                if row.get("sha256") != oid:
                    row["sha256"] = oid
                    filled += 1
            elif oid:
                masked += 1
    save_manifest(rows, manifest_path)
    have = sum(1 for r in rows if r.get("sha256"))
    print("[ok] manifest updated: %d hashes written, %d/%d rows now have sha256"
          % (filled, have, len(rows)))
    if masked:
        print("[warn] %d hashes came back masked - your token probably lacks access to the "
              "gated train repo" % masked)
    return 0 if have == len(rows) else 1


# --------------------------------------------------------------- disk scanning

def index_dir(root: Path):
    """basename -> path, and lowercased basename -> [paths], walking subfolders too."""
    exact = {}
    lower = {}
    dupes = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            if name in exact:
                dupes.append(name)
            else:
                exact[name] = p
            lower.setdefault(name.lower(), []).append(p)
    if dupes:
        print("[warn] %d duplicate basenames across subfolders, first one wins (e.g. %s)"
              % (len(dupes), dupes[0]))
    return exact, lower


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb", buffering=0) as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def ffprobe_stream(path: Path, timeout: int = 180):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries",
           "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration",
           "-of", "json", str(path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "ffprobe timed out"
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        return None, (tail[-1][:180] if tail else "ffprobe failed")
    try:
        info = json.loads(proc.stdout or b"{}")
    except json.JSONDecodeError:
        return None, "ffprobe returned non-json"
    streams = info.get("streams") or []
    if not streams:
        return None, "no video stream"
    s = streams[0]
    fps = 0.0
    raw_fps = s.get("avg_frame_rate") or "0/0"
    try:
        num, _, den = raw_fps.partition("/")
        fps = float(num) / float(den) if float(den or 0) else 0.0
    except (ValueError, ZeroDivisionError):
        fps = 0.0
    duration = float((info.get("format") or {}).get("duration") or 0.0)
    frames = int(s.get("nb_frames") or 0) or (int(round(duration * fps)) if fps else 0)
    return {"codec": s.get("codec_name", "?"), "w": s.get("width"), "h": s.get("height"),
            "fps": fps, "frames": frames, "duration": duration}, ""


def expected_info(row: dict, json_dir: Path | None):
    """Annotation metadata: from the manifest, else from a local annotation json."""
    if row.get("info"):
        return row["info"]
    if json_dir:
        # canonical layout first (renamed to the video id by download_moviechat1k.py),
        # then the upstream json name, then the raw json id
        names = ["%s.json" % row["id"]]
        if row.get("json"):
            names.append(Path(row["json"]).name)
        if row.get("json_id"):
            names.append("%s.json" % row["json_id"])
        for name in names:
            candidate = json_dir / name
            if candidate.is_file():
                try:
                    return (json.loads(candidate.read_text(encoding="utf-8")) or {}).get("info")
                except (json.JSONDecodeError, OSError):
                    return None
    return None


# --------------------------------------------------------------- per-clip check

def resolve_path(row: dict, exact: dict, lower: dict):
    name = row["filename"]
    if name in exact:
        return exact[name], ""
    hits = lower.get(name.lower(), [])
    if len(hits) == 1:
        return hits[0], "case mismatch: on disk as %s" % hits[0].name
    if len(hits) > 1:
        return hits[0], "ambiguous case-insensitive match (%d candidates)" % len(hits)
    stem = Path(name).stem
    for ext in VIDEO_EXTS:
        if stem + ext in exact:
            return exact[stem + ext], "different container: %s" % (stem + ext)
    return None, ""


def check_row(row, exact, lower, level, sha_cache, json_dir, strict_meta):
    res = {"split": row["split"], "id": row["id"], "filename": row["filename"],
           "status": "ok", "detail": "", "expected_size": row["size"],
           "actual_size": "", "path": ""}
    path, note = resolve_path(row, exact, lower)
    if path is None:
        res["status"] = "missing"
        res["detail"] = "not found in --dir"
        return res
    res["path"] = str(path)
    res["detail"] = note

    if level == "exists":
        return res

    try:
        actual = path.stat().st_size
    except OSError as exc:
        res["status"] = "error"
        res["detail"] = "stat failed: %s" % exc
        return res
    res["actual_size"] = actual
    if actual != row["size"]:
        res["status"] = "size_mismatch"
        extra = "  <- partial download" if 0 < actual < row["size"] else ""
        res["detail"] = "%d vs %d (%+d bytes)%s" % (actual, row["size"], actual - row["size"], extra)
        return res

    if level == "sha256":
        want = row.get("sha256")
        if not want:
            res["status"] = "skipped"
            res["detail"] = "no sha256 in manifest (run --refresh-hashes)"
            return res
        key = "%s:%d" % (path, actual)
        got = sha_cache.get(key)
        if got is None:
            try:
                got = sha256_file(path)
            except OSError as exc:
                res["status"] = "error"
                res["detail"] = "read failed: %s" % exc
                return res
            sha_cache[key] = got
        if got != want:
            res["status"] = "hash_mismatch"
            res["detail"] = "sha256 %s... != %s..." % (got[:12], want[:12])
        return res

    if level == "ffprobe":
        probed, err = ffprobe_stream(path)
        if probed is None:
            res["status"] = "corrupt"
            res["detail"] = err
            return res
        desc = "%s %dx%s %.2ffps %d frames" % (probed["codec"], probed["w"] or 0,
                                               probed["h"] or 0, probed["fps"], probed["frames"])
        want = expected_info(row, json_dir)
        problems = []
        if want:
            if want.get("w") and probed["w"] and int(want["w"]) != int(probed["w"]):
                problems.append("width %s vs %s" % (probed["w"], want["w"]))
            if want.get("h") and probed["h"] and int(want["h"]) != int(probed["h"]):
                problems.append("height %s vs %s" % (probed["h"], want["h"]))
            if want.get("fps") and probed["fps"] and abs(float(want["fps"]) - probed["fps"]) > 0.6:
                problems.append("fps %.2f vs %s" % (probed["fps"], want["fps"]))
            wf = int(want.get("num_frame") or 0)
            if wf and probed["frames"]:
                drift = abs(probed["frames"] - wf) / float(wf)
                if drift > 0.02:
                    problems.append("frames %d vs %d (%.1f%%)" % (probed["frames"], wf, drift * 100))
        else:
            desc += " [no reference metadata]"
        if problems:
            res["status"] = "meta_mismatch" if strict_meta else "ok"
            desc += " | " + "; ".join(problems)
        res["detail"] = (res["detail"] + " " + desc).strip()
        return res

    return res


# ------------------------------------------------------------------------ main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, help="flat directory holding the mp4 files")
    ap.add_argument("--manifest", type=Path,
                    default=REPO / "data" / "metadata" / "video_manifest.json")
    ap.add_argument("--check", choices=CHECK_LEVELS, default="size")
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--ids", type=Path, help="moviechat1k_all_1000_ids.txt, cross-checked against the manifest")
    ap.add_argument("--json-dir", type=Path, help="local annotation jsons, used by --check ffprobe")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, help="only check the first N clips")
    ap.add_argument("--resume", action="store_true", help="reuse cached sha256 results")
    ap.add_argument("--cache", type=Path, default=Path(".moviechat_verify_cache.json"))
    ap.add_argument("--report", type=Path, default=Path("moviechat1k_verify_report.csv"))
    ap.add_argument("--redownload-script", type=Path, default=Path("redownload_failed.sh"))
    ap.add_argument("--strict-meta", action="store_true",
                    help="treat ffprobe/annotation metadata drift as a failure")
    ap.add_argument("--no-extra-scan", action="store_true")
    ap.add_argument("--refresh-hashes", action="store_true",
                    help="pull real sha256 values from the Hub into the manifest, then exit")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"),
                    help="HF token with access to the gated train repo")
    args = ap.parse_args()

    if args.refresh_hashes:
        return refresh_hashes(args.manifest, args.token)

    if args.dir is None:
        ap.error("--dir is required (or use --refresh-hashes)")
    if not args.dir.is_dir():
        sys.exit("[fatal] not a directory: %s" % args.dir)
    if args.check == "ffprobe" and not shutil.which("ffprobe"):
        sys.exit("[fatal] --check ffprobe needs ffprobe on PATH (apt install ffmpeg)")

    all_rows = load_manifest(args.manifest)

    if args.ids:
        want = set(x.strip() for x in args.ids.read_text(encoding="utf-8").splitlines() if x.strip())
        have = set("%s/%s" % (r["split"], r["id"]) for r in all_rows)
        if want == have:
            print("[ok] ids file matches the manifest exactly (%d entries)" % len(want))
        else:
            print("[warn] ids file vs manifest: %d ids-only, %d manifest-only"
                  % (len(want - have), len(have - want)))
            for x in sorted(want - have)[:5]:
                print("       ids-only      %s" % x)
            for x in sorted(have - want)[:5]:
                print("       manifest-only %s" % x)

    rows = all_rows
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        sys.exit("[fatal] nothing to check after filtering")

    expected_bytes = sum(r["size"] for r in rows)
    print("[info] manifest %s" % args.manifest)
    print("[info] dir      %s" % args.dir)
    print("[info] clips    %d (%.1f GB expected)" % (len(rows), expected_bytes / 1e9))
    print("[info] check    %s" % args.check)
    if args.check == "sha256":
        no_hash = sum(1 for r in rows if not r.get("sha256"))
        if no_hash:
            print("[warn] %d/%d rows have no sha256 and will be skipped; "
                  "run --refresh-hashes with a token that can read the gated train repo"
                  % (no_hash, len(rows)))

    print("[info] indexing directory ...", flush=True)
    exact, lower = index_dir(args.dir)
    print("[info] %d files on disk" % len(exact))

    sha_cache = {}
    if args.resume and args.cache.is_file():
        try:
            sha_cache = json.loads(args.cache.read_text(encoding="utf-8"))
            print("[info] reusing %d cached hashes" % len(sha_cache))
        except (json.JSONDecodeError, OSError):
            print("[warn] cache unreadable, starting fresh")

    def run_one(r):
        return check_row(r, exact, lower, args.check, sha_cache, args.json_dir, args.strict_meta)

    results = []
    started = time.time()
    heavy = args.check in ("sha256", "ffprobe")
    if heavy and args.workers > 1:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i, res in enumerate(pool.map(run_one, rows), 1):
                results.append(res)
                if i % 25 == 0 or i == len(rows):
                    gb = sum(x["expected_size"] for x in results) / 1e9
                    elapsed = max(time.time() - started, 1e-6)
                    print("  %d/%d  %.1f GB  %.0f MB/s" % (i, len(rows), gb, gb * 1000 / elapsed),
                          flush=True)
    else:
        for i, r in enumerate(rows, 1):
            results.append(run_one(r))
            if i % 200 == 0 or i == len(rows):
                print("  %d/%d" % (i, len(rows)), flush=True)

    if args.check == "sha256" and sha_cache:
        try:
            args.cache.write_text(json.dumps(sha_cache), encoding="utf-8")
        except OSError as exc:
            print("[warn] could not write cache: %s" % exc)

    with args.report.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["split", "id", "filename", "status", "detail",
                                                "expected_size", "actual_size", "path"])
        writer.writeheader()
        writer.writerows(results)

    buckets = {}
    for res in results:
        buckets.setdefault(res["status"], []).append(res)

    print("\n" + "=" * 70)
    print("PASS %d / %d   (train %d, test %d)"
          % (len(buckets.get("ok", [])), len(results),
             sum(1 for r in results if r["split"] == "train" and r["status"] == "ok"),
             sum(1 for r in results if r["split"] == "test" and r["status"] == "ok")))
    for status in ("missing", "size_mismatch", "hash_mismatch", "corrupt",
                   "meta_mismatch", "error", "skipped"):
        items = buckets.get(status, [])
        if not items:
            continue
        print("\n%s (%d)" % (status.upper(), len(items)))
        for it in items[:15]:
            print("  %-5s %-12s %s" % (it["split"], it["id"], it["detail"]))
        if len(items) > 15:
            print("  ... %d more, see %s" % (len(items) - 15, args.report))

    odd_names = [r for r in results if r["status"] == "ok"
                 and ("case mismatch" in r["detail"] or "different container" in r["detail"])]
    if odd_names:
        print("\nNAME NOTES (%d) - content fine, filename differs from the manifest" % len(odd_names))
        for it in odd_names[:10]:
            print("  %-12s %s" % (it["id"], it["detail"]))

    if not args.no_extra_scan:
        expected_names = set(r["filename"] for r in all_rows)
        expected_lower = set(n.lower() for n in expected_names)
        extra = sorted(n for n in exact
                       if n.lower().endswith(VIDEO_EXTS)
                       and n not in expected_names
                       and n.lower() not in expected_lower)
        if extra:
            print("\nUNEXPECTED VIDEOS (%d) - on disk but not part of the 1000" % len(extra))
            for n in extra[:15]:
                print("  %s" % n)
            if len(extra) > 15:
                print("  ... %d more" % (len(extra) - 15))
            print("  reminder: 49 AW* clips exist in both repos and are counted once, as test")
        partial = sorted(n for n in exact if n.endswith((".incomplete", ".part", ".tmp")))
        if partial:
            print("\nPARTIAL DOWNLOAD ARTIFACTS (%d): %s" % (len(partial), partial[:3]))

    failed = [r for r in results if r["status"] not in ("ok", "skipped")]
    if failed:
        by_key = {(r["split"], r["id"]): r for r in all_rows}
        lines = ["#!/usr/bin/env bash",
                 "# written by verify_moviechat1k.py - re-fetch only the clips that failed",
                 "# the train repo is gated: run `huggingface-cli login` first",
                 "set -euo pipefail",
                 'DEST="%s"' % args.dir,
                 'TMP="$DEST/_refetch"', ""]
        for r in failed:
            m = by_key.get((r["split"], r["id"]))
            if not m:
                continue
            lines.append(
                'huggingface-cli download %s --repo-type dataset --include "%s" --local-dir "$TMP" '
                '&& mv -f "$TMP/%s" "$DEST/%s"' % (m["repo"], m["repo_path"], m["repo_path"], m["filename"]))
        lines.append('rm -rf "$TMP"')
        args.redownload_script.write_text("\n".join(lines) + "\n", encoding="utf-8")
        try:
            os.chmod(args.redownload_script, 0o755)
        except OSError:
            pass
        print("\n[next] fixup script for %d clips: %s" % (len(failed), args.redownload_script))

    print("[next] full report: %s" % args.report)
    print("=" * 70)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

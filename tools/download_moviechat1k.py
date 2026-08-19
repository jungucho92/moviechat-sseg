#!/usr/bin/env python3
"""
Download all 1000 MovieChat-1K clips (830 train + 170 test) into ONE flat folder.

Everything is named by the canonical id from moviechat1k_manifest_1000.json, which is
the mp4-side id. The repo's inconsistent json names are normalised on the way out, so
video and annotation always share a filename:

    raw_videos/S04E03-7.mp4  + jsons/S04E3-7.json    ->  videos/S04E03-7.mp4  + jsons/S04E03-7.json
    raw_videos/UWA-5.mp4     + jsons/179.json        ->  videos/UWA-5.mp4     + jsons/UWA-5.json
    raw_videos/s03e02-3.mp4  + jsons/s02e10-3.json   ->  videos/s03e02-3.mp4  + jsons/s03e02-3.json

The 49 AW* clips that exist in both repos are fetched once, from the test repo.

Requires:  pip install "huggingface_hub>=0.23"
           hf auth login          (the train repo is gated - accept its terms first)

Examples
    python download_moviechat1k.py                          # -> ./videos
    python download_moviechat1k.py --with-json              # -> ./videos ./jsons ./gt
    python download_moviechat1k.py --split test --workers 8
    python download_moviechat1k.py --dry-run
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError
except ImportError:
    sys.exit('[fatal] pip install "huggingface_hub>=0.23"')


def load_manifest(path: Path) -> list:
    if not path.is_file():
        sys.exit("[fatal] manifest not found: %s (pass --manifest)" % path)
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not rows:
        sys.exit("[fatal] manifest is empty")
    return rows


def plan(rows: list, args) -> list:
    """Build (repo, repo_path, destination) jobs, renaming to the canonical id."""
    jobs = []
    for r in rows:
        jobs.append((r["repo"], r["repo_path"], args.dest / r["filename"], r["size"]))
        if args.with_json:
            jobs.append((r["repo"], r["json"], args.json_dir / ("%s.json" % r["id"]), None))
            if r.get("gt"):
                jobs.append((r["repo"], r["gt"], args.gt_dir / ("%s.json" % r["id"]), None))
    return jobs


def already_ok(dest: Path, size) -> bool:
    if not dest.is_file():
        return False
    if size is None:
        return dest.stat().st_size > 0
    return dest.stat().st_size == size


def fetch_one(job, args) -> tuple:
    repo, repo_path, dest, size = job
    if args.skip_existing and already_ok(dest, size):
        return ("skip", dest.name, "")
    if args.dry_run:
        return ("plan", dest.name, "%s:%s" % (repo, repo_path))

    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = args.staging / dest.stem
    last = ""
    for attempt in range(1, args.retries + 1):
        try:
            got = hf_hub_download(repo_id=repo, filename=repo_path, repo_type="dataset",
                                  local_dir=str(staging), token=args.token)
            tmp = dest.with_suffix(dest.suffix + ".part")
            shutil.move(got, tmp)
            os.replace(tmp, dest)
            shutil.rmtree(staging, ignore_errors=True)
            if size is not None and dest.stat().st_size != size:
                last = "size %d != %d" % (dest.stat().st_size, size)
                continue
            return ("ok", dest.name, "")
        except GatedRepoError:
            return ("gated", dest.name,
                    "accept the terms at https://huggingface.co/datasets/%s and `hf auth login`" % repo)
        except (RepositoryNotFoundError, EntryNotFoundError) as exc:
            return ("notfound", dest.name, "%s: %s" % (repo_path, exc.__class__.__name__))
        except Exception as exc:  # network hiccups, disk full, ...
            last = "%s: %s" % (exc.__class__.__name__, str(exc)[:160])
            if attempt < args.retries:
                time.sleep(min(2 ** attempt, 30))
    shutil.rmtree(staging, ignore_errors=True)
    return ("fail", dest.name, last)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=Path("./videos"), help="flat video folder")
    ap.add_argument("--json-dir", type=Path, default=Path("./jsons"))
    ap.add_argument("--gt-dir", type=Path, default=Path("./gt"))
    ap.add_argument("--manifest", type=Path,
                    default=REPO / "data" / "metadata" / "video_manifest.json")
    ap.add_argument("--split", choices=["train", "test", "all"], default="all")
    ap.add_argument("--with-json", action="store_true", help="also fetch annotations (and test gt)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--limit", type=int, help="only the first N clips (smoke test)")
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false",
                    help="re-download even if a correctly sized file is already there")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--staging", type=Path, default=Path(".hf_staging"))
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN") or
                    os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    args = ap.parse_args()

    rows = load_manifest(args.manifest)
    if args.split != "all":
        rows = [r for r in rows if r["split"] == args.split]
    if args.limit:
        rows = rows[:args.limit]

    jobs = plan(rows, args)
    total_bytes = sum(r["size"] for r in rows)
    print("[info] clips   %d  (%.1f GB)" % (len(rows), total_bytes / 1e9))
    print("[info] files   %d to fetch" % len(jobs))
    print("[info] videos  -> %s" % args.dest.resolve())
    if args.with_json:
        print("[info] jsons   -> %s   (renamed to the video id)" % args.json_dir.resolve())
        print("[info] gt      -> %s   (test split only)" % args.gt_dir.resolve())

    if not args.dry_run:
        args.dest.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(args.dest).free
        if free < total_bytes * 1.05:
            print("[warn] only %.1f GB free, need about %.1f GB" % (free / 1e9, total_bytes / 1e9))

    counts = {}
    problems = []
    started = time.time()

    def record(i, result):
        status, name, detail = result
        counts[status] = counts.get(status, 0) + 1
        if status in ("fail", "gated", "notfound"):
            problems.append((status, name, detail))
            print("  [%s] %s  %s" % (status, name, detail), flush=True)
        if i % 20 == 0 or i == len(jobs):
            el = max(time.time() - started, 1e-6)
            print("  %d/%d  ok=%d skip=%d fail=%d  %.0f files/min"
                  % (i, len(jobs), counts.get("ok", 0), counts.get("skip", 0),
                     len(problems), i / el * 60), flush=True)

    if args.workers > 1:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(fetch_one, j, args) for j in jobs]
            for i, fut in enumerate(cf.as_completed(futures), 1):
                record(i, fut.result())
    else:
        for i, job in enumerate(jobs, 1):
            record(i, fetch_one(job, args))

    print("\n" + "=" * 66)
    for k in ("ok", "skip", "plan", "fail", "gated", "notfound"):
        if counts.get(k):
            print("%-9s %d" % (k, counts[k]))
    if problems:
        print("\nre-run the same command to retry the %d failures (finished files are skipped)"
              % len(problems))
    else:
        print("\nall done. now verify:")
        print("  python verify_moviechat1k.py --dir %s --ids moviechat1k_all_1000_ids.txt" % args.dest)
    print("=" * 66)
    shutil.rmtree(args.staging, ignore_errors=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

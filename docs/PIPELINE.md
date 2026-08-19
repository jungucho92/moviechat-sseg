# Pipeline

Three stages. Stage 1 and 2 are only needed if you want the pixels; the annotations in
`data/` are already committed and stand on their own.

Stage 3a is how `data/scene` and `data/shot` were produced and is kept for provenance;
users of the released data start at stage 1 or 3b.

```
                      Hugging Face                     annotation tool json
                           │                                    │
             ┌─────────────┴─────────────┐                      │
   (1) DATA  │ download_moviechat1k.py   │      (3) ANNOTATION  │ extract_scene_labels.py
             │ verify_moviechat1k.py     │          CONVERSION  │        │
             └─────────────┬─────────────┘                      │        ├── data/scene/
                           │                                    │        ├── data/shot/
                        ./videos                                │        └── video_meta.csv
                           │                                    │              │
             ┌─────────────┴─────────────┐                      │        make_bassl_anno.py
   (2) PRE   │ shot_detect.py (optional) │                      │              │
   PROCESS   │ get_keyframes.py          │◀── data/shot ────────┘   anno.test.ndjson
             └─────────────┬─────────────┘
                           │
                     ./240P_frames
```

---

## 0. Setup

```bash
pip install -r requirements.txt
hf auth login          # MovieChat-1K_train is gated: accept its terms first
# ffmpeg is optional, only for `--check ffprobe`
```

Disk: ~137 GB for the videos, plus ~15-25 GB for keyframes depending on resolution.

---

## 1. Data

```bash
# 1000 videos into one flat folder, canonical filenames
python tools/download_moviechat1k.py \
    --manifest data/metadata/video_manifest.json \
    --dest ./videos --workers 8

# integrity: presence + exact byte size (fast)
python tools/verify_moviechat1k.py \
    --manifest data/metadata/video_manifest.json \
    --dir ./videos --ids data/metadata/video_ids.txt

# stronger: content hashes (reads 137 GB, resumable)
export HF_TOKEN=hf_xxx
python tools/verify_moviechat1k.py --manifest data/metadata/video_manifest.json --refresh-hashes
python tools/verify_moviechat1k.py --manifest data/metadata/video_manifest.json \
    --dir ./videos --check sha256 --workers 8 --resume
```

The downloader is idempotent: re-run it after a network failure and completed files are
skipped. Failures produce `redownload_failed.sh` with just the missing clips.

Optionally fetch the MovieChat annotations too:
`--with-json --json-dir ./jsons --gt-dir ./gt`.

---

## 2. Preprocessing

### 2a. Keyframes from the released shot lists (recommended)

The scene labels index into `data/shot`, so extract keyframes from exactly those shots:

```bash
python tools/get_keyframes.py \
    --shot-dir data/shot --videos-dir ./videos --frames-dir ./240P_frames \
    --resize-height 240 --workers 8

# report only, compares shot lists against the images on disk
python tools/get_keyframes.py --shot-dir data/shot --frames-dir ./240P_frames --audit
```

`get_keyframes.py` imports its logic from `shot_detect.py`, so keep both in `tools/`.

### 2b. Running shot detection yourself (optional)

Only needed for new videos, or to compare detectors. The result will **not** align with
`data/scene`.

```bash
python tools/shot_detect.py \
    --videos-dir ./videos --shot-dir ./shot_pyscenedetect --frames-dir ./240P_frames \
    --resize-height 240 --workers 8

python tools/shot_detect.py --videos-dir ./videos --only-detect --workers 8   # stage 1 only
python tools/shot_detect.py --videos-dir ./videos --limit 3 --overwrite       # smoke test
```

Defaults: `ContentDetector(threshold=27, min_scene_len=15)`, 3 keyframes per shot,
`--keyframe-mode segment`, `--short-shot pad`.

---

## 3. Annotation conversion

### 3a. Raw label json -> release files

This is how `data/scene`, `data/shot` and `video_meta.csv` were produced. Exporting the
shot list from the same json is what guarantees the alignment invariant.

```bash
python tools/extract_scene_labels.py \
    --label-dir /path/to/raw_labels \
    --out-dir       data/scene \
    --shots-out-dir data/shot \
    --meta-out      data/metadata/video_meta.csv

# validate first, write nothing
python tools/extract_scene_labels.py --label-dir /path/to/raw_labels --dry-run
```

### 3b. Release files -> BaSSL ndjson

This is the one step every user runs; the output is not committed to the repository.

```bash
# all 1000 videos
python tools/make_bassl_anno.py \
    --scene-dir data/scene --shot-dir data/shot \
    --out-dir annotations/bassl

# plus one file per category
python tools/make_bassl_anno.py \
    --scene-dir data/scene --shot-dir data/shot --out-dir annotations/bassl \
    --type all movie documentary tvseries --type-csv data/metadata/video_type.csv

# add BaSSL's knn-validation fields (vid2idx.json is written either way)
python tools/make_bassl_anno.py --with-global-ids
```

---

## 4. Release checks

```bash
python tools/validate_release.py --write-checksums   # structure + alignment + checksums
python tools/dataset_stats.py                        # stats.json + markdown table
```

`validate_release.py` exits non-zero on any structural error, so it can gate CI.

---

## Using it with BaSSL

Three of BaSSL's paths are hardcoded, so the file names matter:

```
bassl/data/movienet/
├── anno/
│   ├── anno.test.ndjson                        <- annotations/bassl/anno.test.ndjson
│   └── vid2idx.json                            <- annotations/bassl/vid2idx.json
├── scene318/shot_movie318/<vid>.txt            <- data/shot/<video_id>.txt  (as-is)
└── 240P_frames/<vid>/shot_0000_img_0.jpg       <- tools/get_keyframes.py
```

```bash
make anno-types
DEST=/path/to/bassl/data/movienet
mv "$DEST/anno/vid2idx.json" "$DEST/anno/vid2idx.movienet.json" 2>/dev/null   # keep BaSSL's original
cp annotations/bassl/anno.test.ndjson annotations/bassl/vid2idx.json "$DEST/anno/"
mkdir -p "$DEST/scene318/shot_movie318" && cp data/shot/*.txt "$DEST/scene318/shot_movie318/"
```

What reads what:

| file | read by | fields used |
|---|---|---|
| `anno.test.ndjson` | `dataset/movienet.py` | `video_id`, `shot_id`, `num_shot`, `boundary_label` |
| | knn validation during pre-training | `invideo_scene_id`, `global_video_id`, `global_scene_id` (`--with-global-ids`) |
| `vid2idx.json` | `finetune/utils/metric.py` (`MovieNetMetric`) | video id to tensor index |
| `shot_movie318/<vid>.txt` | same metric, for recall@3s and mIoU | second field = shot end frame |

To evaluate a single genre, point BaSSL at `annotations/bassl/<genre>/` &mdash; the ndjson
and the `vid2idx.json` in that folder belong together and cover only that genre.

# File formats

Every annotation file is plain text or ndjson, ASCII, LF line endings, and sorted by
video id. Frame and shot indices are **0-based and inclusive on both ends**.

---

## 1. `data/shot/<video_id>.txt`

Shot boundaries in **frame** indices. One shot per line, two space-separated integers.

```
0 317
318 421
422 546
```

Invariants (checked by `tools/validate_release.py`):

- line *i* is shot id *i*; there is no explicit id column
- `start <= end`
- the list starts at frame 0
- consecutive shots are contiguous: `start[i+1] == end[i] + 1`
- shot count == number of lines

`length` of shot *i* in frames is `end - start + 1`. Note that
`tools/make_bassl_anno.py` writes `end - start` by default, to stay bit-compatible with
the earlier conversion script; `--length-mode count` switches to `end - start + 1`.

---

## 2. `data/scene/<video_id>.txt`

Scene boundaries in **shot ids** (indices into the file above). One scene per line.

```
0 10
11 41
42 45
```

Invariants:

- `start <= end`
- starts at shot 0
- contiguous, non-overlapping: `start[i+1] == end[i] + 1`
- the last scene ends at the last shot: `end[-1] == num_shots - 1`

The last invariant is the alignment contract between `data/shot` and `data/scene`. If it
does not hold, the two files describe different shot segmentations and must not be used
together.

The source annotation stores this as `scenes[].shot_id_list`, a `[first, last]` pair
rather than an enumeration. `tools/extract_scene_labels.py` also accepts an enumerated
list and collapses it, reporting anything non-contiguous.

---

## 3. `data/metadata/`

### `video_ids.txt`

1000 lines, `train/<id>` or `test/<id>`. The prefix records which MovieChat-1K repo the
video comes from; every tool strips it, so a bare id list works too.

### `video_manifest.json`

One object per video:

```json
{
  "split": "test",
  "id": "1",
  "filename": "1.mp4",
  "repo": "Enxin/MovieChat-1K-test",
  "repo_path": "videos/1.mp4",
  "size": 25940350,
  "sha256": "eee0b597...",
  "json": "annotations/1.json",
  "json_id": "1",
  "gt": "gt/gt/1.json",
  "url": "https://huggingface.co/datasets/...",
  "info": {"num_frame": 9624, "fps": 24, "w": 852, "h": 480, "class": "movie"}
}
```

`sha256` is the git-lfs hash. It is present for the 170 test videos and `null` for the
830 train videos, because the train repo is gated and Hugging Face masks LFS hashes for
anonymous callers; fill them in with
`python tools/verify_moviechat1k.py --refresh-hashes` using a token that has access.

`info` carries MovieChat's own metadata and is only available for the test videos.

### `video_type.csv`

```csv
video_id,type
1,documentary
S04E03-7,tvseries
```

`type` is one of `movie`, `documentary`, `tvseries`. Exactly 1000 rows, keyed on the same
canonical ids.

### `video_meta.csv` (generated)

Derived from the annotation source by `tools/extract_scene_labels.py --meta-out`.

```csv
video_id,width,height,num_shots,num_frames,duration_sec,fps,source_filename
1,1024,432,66,9620,401.092,23.984,1.mp4
```

`fps` is `num_frames / duration_sec` from the last shot's end timestamp, not a container
field, so it is an estimate.

---

## 4. `annotations/bassl/anno.test.ndjson`

**Generated, not committed.** Build it with `make anno-types` (see
`../annotations/README.md`).

One JSON object per line, one line per shot, ordered by video id then shot id. This is
the layout `kakaobrain/bassl` reads in `dataset/movienet.py`.

```json
{"video_id":"1","shot_id":"0000","num_shot":65,"boundary_label":0,"invideo_scene_id":0,"length":317}
```

| field | type | meaning |
|---|---|---|
| `video_id` | str | canonical video id |
| `shot_id` | str | shot index, zero padded to 4 digits, matches `shot_0000_img_0.jpg` |
| `num_shot` | int | **last shot index** of the video (`--num-shot count` for the count) |
| `boundary_label` | int | 1 if this shot is the last shot of its scene, else 0 |
| `invideo_scene_id` | int | 0-based scene index inside the video |
| `length` | int | shot length in frames |

Optional fields added by `--with-global-ids`, needed only by BaSSL's knn validation path:

| field | type | meaning |
|---|---|---|
| `global_video_id` | int | index of the video in the file |
| `global_scene_id` | int | scene index running across all videos |

Per-category files live in `annotations/bassl/<type>/anno.test.ndjson` and contain the
same schema restricted to that category.

Caveat: the final shot of a video gets `boundary_label = 1` because it closes the last
scene, even though no transition follows it. This reproduces the original conversion
script. Use `--last-shot-label 0` or `-1` to change it; BaSSL applies `abs()` to the
label, so `-1` behaves as "ignore" only if your evaluation code handles it.

---

## 5. `annotations/bassl/vid2idx.json`

**Generated together with the ndjson**, never on its own. A flat mapping from video id to
a contiguous integer index, in the same order as the videos appear in the accompanying
`anno.test.ndjson`:

```json
{"1": 0, "10": 1, "100": 2, "101": 3, "...": 4}
```

BaSSL's `MovieNetMetric` (`finetune/utils/metric.py`) loads it from the hardcoded path
`bassl/data/movienet/anno/vid2idx.json` and uses it to turn string video ids into tensors,
because torchmetrics states must be numeric:

```python
self.vidx_data.append(pred.new_tensor(self.vid2idx[vid], dtype=torch.long))
```

The ids are **MovieChat-SSeg ids** (`"1"`, `"AWA-1"`, `"S04E03-7"`, `"s03e02-3"`), taken
from the video list that produced the sibling ndjson &mdash; not MovieNet imdb ids. BaSSL's
own bundled `vid2idx.json` contains 1100 `tt*` ids and shares nothing with this one, so it
has to be replaced rather than merged.

Invariants:

- the key set is exactly the set of `video_id` values in the sibling `anno.test.ndjson`
- values are `0 .. n-1` with no gaps
- the per-genre folders each get their own file, indexed within that genre only

Never mix a `vid2idx.json` from one folder with an ndjson from another: a missing key
raises `KeyError` in the middle of evaluation. `tools/make_bassl_anno.py` writes both
from the same video list by default; `--no-vid2idx` disables it.

The same metric also reads shot timing files from
`bassl/data/movienet/scene318/shot_movie318/<vid>.txt` and parses them as
`shot_list[shot_id].split(" ")[1]`, i.e. the second field is the shot's end frame. That is
byte-compatible with `data/shot/<video_id>.txt` from §1, so those files can be copied over
unchanged.

---

## 6. Keyframes (not distributed)

Produced by `tools/get_keyframes.py`, layout expected by BaSSL:

```
240P_frames/<video_id>/shot_0000_img_0.jpg
240P_frames/<video_id>/shot_0000_img_1.jpg
240P_frames/<video_id>/shot_0000_img_2.jpg
```

Three keyframes per shot, taken at the centers of three equal sub-segments of the shot.
Shots shorter than 3 frames repeat frames so that the count stays exactly 3
(`--short-shot truncate` writes fewer files instead).

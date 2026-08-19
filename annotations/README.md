# annotations/

**This folder is intentionally empty in git.** The training-ready annotation files are
generated from `../data/` in a few seconds, so they are not committed.

## Build them

```bash
# from the repository root
make anno-types
```

or, without make:

```bash
python tools/make_bassl_anno.py \
    --scene-dir data/scene --shot-dir data/shot --out-dir annotations/bassl \
    --type all movie documentary tvseries --type-csv data/metadata/video_type.csv
```

Result &mdash; **each ndjson comes with its own `vid2idx.json`**, they are a pair:

```
annotations/bassl/
├── anno.test.ndjson                1000 videos, 116,442 rows
├── vid2idx.json                    {"1": 0, "10": 1, ...}   1000 entries
├── movie/{anno.test.ndjson, vid2idx.json}          531 videos,  63,437 rows
├── documentary/{anno.test.ndjson, vid2idx.json}    217 videos,  19,531 rows
└── tvseries/{anno.test.ndjson, vid2idx.json}       252 videos,  33,474 rows
```

## Why vid2idx.json ships with every ndjson

BaSSL's evaluation metric is not optional about it. `finetune/utils/metric.py` does:

```python
class MovieNetMetric(torchmetrics.Metric):
    def __init__(self):
        self.vid2idx = json.load(open("bassl/data/movienet/anno/vid2idx.json", "r"))
        self.idx2vid = {idx: vid for vid, idx in self.vid2idx.items()}
        self.shot_path = "bassl/data/movienet/scene318/shot_movie318"

    def update(self, vid, sid, pred, gt):
        self.vidx_data.append(pred.new_tensor(self.vid2idx[vid], dtype=torch.long))
```

torchmetrics states have to be tensors, so the string video id is encoded through
`vid2idx`. A missing file is a crash at the start of evaluation; a file whose key set does
not match the ndjson is a `KeyError` mid-epoch. Generating both together from the same
video list is what keeps them consistent, which is why it is the default. Use
`--no-vid2idx` only if you are not evaluating with BaSSL.

The same metric also reads `{shot_path}/{vid}.txt` and takes
`shot_list[shot_id].split(" ")[1]` as the shot's end frame &mdash; that is exactly the
format of `../data/shot/`, so those files drop in unchanged. See "Placing the files"
below.

## Placing the files for BaSSL

```
bassl/data/movienet/
├── anno/
│   ├── anno.test.ndjson              <- annotations/bassl/anno.test.ndjson
│   └── vid2idx.json                  <- annotations/bassl/vid2idx.json
├── scene318/shot_movie318/<vid>.txt  <- data/shot/<video_id>.txt   (same format)
└── 240P_frames/<vid>/shot_XXXX_img_K.jpg   <- tools/get_keyframes.py
```

Both metric paths are hardcoded in BaSSL, so the names above matter.

> **BaSSL already ships a `vid2idx.json` at that exact path.** It holds 1100 MovieNet
> imdb ids (`tt0032138`, `tt0035423`, ...) and shares **zero** ids with MovieChat-SSeg,
> whose ids look like `1`, `AWA-1`, `S04E03-7`. You must overwrite it, otherwise
> `MovieNetMetric.update()` raises `KeyError: '1'` on the first batch. Back up the
> original if you still want to evaluate on MovieNet:
>
> ```bash
> mv "$DEST/anno/vid2idx.json" "$DEST/anno/vid2idx.movienet.json"   # keep the original
> cp annotations/bassl/vid2idx.json "$DEST/anno/"
> ```
>
> The same applies to `scene318/shot_movie318/`: our filenames are `1.txt`,
> `AWA-1.txt`, ... so they land alongside MovieNet's `tt*.txt` without collision, but the
> ndjson decides which ones are actually read.

One JSON object per line, one line per shot, in the field order
[BaSSL](https://github.com/kakaobrain/bassl) reads:

```json
{"video_id":"1","shot_id":"0000","num_shot":65,"boundary_label":0,"invideo_scene_id":0,"length":317}
```

## Useful flags

| flag | effect |
|---|---|
| `--type all` | only the combined file (default) |
| `--with-global-ids` | adds `global_video_id` / `global_scene_id` for BaSSL knn validation |
| `--no-vid2idx` | skip `vid2idx.json` (written by default; BaSSL evaluation needs it) |
| `--num-shot count` | `num_shot` becomes the shot count instead of the last shot index |
| `--length-mode count` | `length` becomes `end - start + 1` instead of `end - start` |
| `--last-shot-label 0` | do not mark the final shot of a video as a boundary |
| `--id-list <file>` | restrict to a subset of video ids |

Field semantics and the reasoning behind the defaults: `../docs/FORMATS.md` §4 and
`../docs/NOTES.md` §5.

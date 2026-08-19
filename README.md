# MovieChat-SSeg

**MovieChat-SSeg** extends [MovieChat-1K](https://huggingface.co/datasets/Enxin/MovieChat-1K_train)
with manually annotated scene boundaries across **1000 videos** spanning movies, TV series
and documentaries, together with the shot segmentation the annotations are defined on and
the full preprocessing pipeline.

MovieChat-1K is a long-video QA dataset and ships no scene structure. This repository adds
that layer: for every video, a shot list and a manually annotated partition of those shots
into scenes, in a format directly consumable by
[BaSSL](https://github.com/kakaobrain/bassl) and other MovieNet-style scene segmentation
models.

Introduced in *Video Scene Segmentation with Genre and Duration Signals* (ICLR 2026).
The paper uses production-level metadata &mdash; genre conventions and shot duration
statistics &mdash; as priors for scene segmentation, so `data/metadata/video_type.csv`
(genre) and the shot lengths in `data/shot` are first-class parts of this release, not
side information.

> **Videos are not redistributed here.** Only annotations, metadata and code.
> `tools/download_moviechat1k.py` fetches the source videos from Hugging Face.

---

## What is in here

```
moviechat-sseg/
├── data/                              the release payload (small, versioned in git)
│   ├── shot/<video_id>.txt            1000 files, shot boundaries, inclusive FRAME indices
│   ├── scene/<video_id>.txt           1000 files, scene boundaries, inclusive SHOT ids
│   ├── metadata/
│   │   ├── video_ids.txt              1000 ids as "train/<id>" / "test/<id>"
│   │   ├── video_manifest.json        source repo, path, byte size, sha256, split
│   │   ├── video_type.csv             movie / documentary / tvseries
│   │   ├── video_meta.csv             width, height, fps, num_frames  (optional, not yet built)
│   │   └── stats.json                 dataset statistics             (generated)
│
├── annotations/                       EMPTY in git - built by `make anno-types`
│   └── bassl/anno.test.ndjson         116,442 rows, BaSSL format
│       ├── vid2idx.json               video_id -> int, required by BaSSL's metric
│       └── {movie,documentary,tvseries}/   same pair, per genre
│
├── tools/                             every script, see docs/PIPELINE.md
├── docs/
│   ├── FORMATS.md                     exact file formats
│   ├── PIPELINE.md                    end-to-end reproduction
│   └── NOTES.md                       known issues and design decisions
└── Makefile                           one-line entry points
```

`data/` is the release payload and is what you clone: 8.4 MB, about 0.6 MB compressed.

`annotations/` is **not committed**. It is 26 MB of pure redundancy &mdash; every row is
derivable from `data/shot` and `data/scene` &mdash; and one command rebuilds it in a few
seconds. See the next section.

---

## Build the training annotation

The BaSSL-format files are generated, not shipped. **Run this once after cloning:**

```bash
make anno-types
```

<details>
<summary>without make</summary>

```bash
python tools/make_bassl_anno.py \
    --scene-dir data/scene --shot-dir data/shot --out-dir annotations/bassl \
    --type all movie documentary tvseries --type-csv data/metadata/video_type.csv
```
</details>

No dependencies beyond the Python standard library, no videos needed. It produces:

```
annotations/bassl/anno.test.ndjson + vid2idx.json     1000 videos, 116,442 rows
annotations/bassl/movie/       (same pair)             531 videos,  63,437 rows
annotations/bassl/documentary/ (same pair)             217 videos,  19,531 rows
annotations/bassl/tvseries/    (same pair)             252 videos,  33,474 rows
```

Each `anno.test.ndjson` is written together with a `vid2idx.json` mapping
`video_id -> int`. They are a pair: BaSSL's `MovieNetMetric` loads `vid2idx.json` to
encode video ids as tensors during evaluation, so a mismatch between the two is a crash.
Generating them in one step is what keeps them in sync.

```json
{"video_id":"1","shot_id":"0000","num_shot":65,"boundary_label":0,"invideo_scene_id":0,"length":317}
```

[annotations/README.md](annotations/README.md) documents the remaining flags
(`num_shot`, `length`, the final-shot label, BaSSL's knn-validation fields) and shows
where each file goes inside a BaSSL checkout.

## Dataset at a glance

| | |
|---|---|
| videos | **1000** (830 from the MovieChat-1K train repo, 170 from test) |
| shots | **116,442** manually verified shot boundaries |
| scenes | **7,830** manually annotated scene boundaries |
| total video size | 137.0 GB (not distributed here) |
| categories | movie 531, documentary 217, tvseries 252 |
| shot annotations | `data/shot/`, one file per video |
| scene annotations | `data/scene/`, one file per video |
| annotated duration | ~128 hours (11.05 M frames) |

| type | videos | shots | scenes | shots/video | scenes/video | shots/scene | boundary ratio |
|---|---|---|---|---|---|---|---|
| all | 1000 | 116,442 | 7,830 | 116.4 | 7.8 | 14.9 | 6.7% |
| movie | 531 | 63,437 | 4,769 | 119.5 | 9.0 | 13.3 | 7.5% |
| documentary | 217 | 19,531 | 1,260 | 90.0 | 5.8 | 15.5 | 6.5% |
| tvseries | 252 | 33,474 | 1,801 | 132.8 | 7.2 | 18.6 | 5.4% |

Regenerate with `python tools/dataset_stats.py`; the machine readable version lives in
`data/metadata/stats.json`.

Distributions (all videos):

| | median | p10 | p90 | min | max |
|---|---|---|---|---|---|
| shot length (frames) | 64 | 26 | 181 | 1 | 6872 |
| shots per video | 115.5 | &mdash; | &mdash; | 12 | 332 |
| scenes per video | 7 | &mdash; | &mdash; | 1 | 38 |

Total annotated material: 11,050,957 frames, roughly **128 hours** at 24 fps.
`boundary ratio` is scenes / shots, i.e. the fraction of shots that carry a positive
`boundary_label`. Documentaries have the longest scenes in shot count while movies cut
into scenes most frequently.

Category split by source repo (from `video_manifest.json`):

| | movie | documentary | tvseries | total |
|---|---|---|---|---|
| MovieChat-1K train | 522 | 56 | 252 | 830 |
| MovieChat-1K test | 9 | 161 | 0 | 170 |

---

## Integrity

```bash
python tools/validate_release.py     # structure, invariants, shot/scene alignment
```

The current release passes with **0 structural problems** across all 1000 videos: shot
lists are contiguous from frame 0, scene lists are contiguous shot partitions, and every
scene list ends exactly at its video's last shot.

Content integrity is handled by git itself, so no checksum file is committed.
`.gitattributes` pins LF line endings, which is the one way a clean checkout could
otherwise alter the files. If you publish a tarball, a Zenodo record or a Hugging Face
mirror, generate checksums for that artifact with
`python tools/validate_release.py --write-checksums`.

## Quickstart

### Use the annotations only

```python
def read_pairs(path):
    with open(path) as fh:
        return [tuple(int(x) for x in ln.split()) for ln in fh if ln.strip()]

shots  = read_pairs("data/shot/1.txt")    # [(0, 317), (318, 421), ...]  frame ranges
scenes = read_pairs("data/scene/1.txt")   # [(0, 10),  (11, 41),  ...]   shot id ranges

# frame range of the first scene
s0, s1 = scenes[0]
print(shots[s0][0], shots[s1][1])         # 0 3651
```

### Reproduce everything

```bash
pip install -r requirements.txt
hf auth login                             # the MovieChat-1K train repo is gated

make anno-types    # BaSSL ndjson, all videos and per genre  (seconds, no deps)
make download      # ~137 GB into ./videos, flat, canonical filenames
make verify        # size / sha256 / decode check against the manifest
make keyframes     # 3 keyframes per shot into ./240P_frames, using data/shot
make validate      # release integrity check
```

See [docs/PIPELINE.md](docs/PIPELINE.md) for the full command list and options.

---

## The three stages

**1. Data** &mdash; obtain and verify the source videos.
`tools/download_moviechat1k.py`, `tools/verify_moviechat1k.py`,
`data/metadata/video_manifest.json`.
The 1000 canonical ids resolve several naming inconsistencies in the upstream repos
(see [docs/NOTES.md](docs/NOTES.md)).

**2. Preprocessing** &mdash; shots and keyframes.
`data/shot/` is the *annotated* shot segmentation and is what `data/scene/` indexes into,
so use it as-is when working with the labels. `tools/shot_detect.py` is provided to
reproduce shot detection from scratch with PySceneDetect (useful for new videos or for
comparing detectors), and `tools/get_keyframes.py` turns any shot list into the
`shot_<idx>_img_<k>.jpg` layout that BaSSL expects.

**3. Annotation conversion** &mdash; from raw labels to a trainable format.
`tools/extract_scene_labels.py` strips the annotation tool's json down to
`data/scene/` (+ `data/shot/`, `+ video_meta.csv`), and `tools/make_bassl_anno.py`
converts that into `anno.test.ndjson`.

---

## Annotation protocol

Scene boundaries are annotated **at shot granularity**: annotators grouped consecutive
shots into scenes rather than placing frame-level cuts. Every video is fully covered with
no gaps and no overlaps, so each annotation is a complete partition of that video's shot
sequence &mdash; an invariant `tools/validate_release.py` enforces over all 1000 videos.

The shot segmentation in `data/shot` is the one the annotators worked on, exported from
the labelling tool, which is why the shot ids in `data/scene` index into it exactly.

For the annotation guideline, the annotator setup and the quality control procedure, see
the ICLR 2026 paper linked above.

## Formats

`data/shot/<video_id>.txt` &mdash; one shot per line, inclusive **frame** indices:

```
0 317
318 421
422 546
```

`data/scene/<video_id>.txt` &mdash; one scene per line, inclusive **shot ids**:

```
0 10
11 41
```

`annotations/bassl/anno.test.ndjson` &mdash; one shot per line:

```json
{"video_id":"1","shot_id":"0000","num_shot":65,"boundary_label":0,"invideo_scene_id":0,"length":317}
```

Full specification, including the invariants every file satisfies:
[docs/FORMATS.md](docs/FORMATS.md).

---

## Citation

If you use MovieChat-SSeg, please cite the paper that introduces it, and the underlying
datasets.

> Jungu Cho, Seong Jong Ha, Hae-Gon Jeon.
> **Video Scene Segmentation with Genre and Duration Signals.** ICLR 2026, pp. 38453&ndash;38479.
> [[paper]](https://proceedings.iclr.cc/paper_files/paper/2026/file/40dafa6e0b8dbfb9f86272b52cc08a5d-Paper-Conference.pdf)

```bibtex
@inproceedings{cho2026vsswgds,
  author    = {Cho, Jungu and Ha, Seong Jong and Jeon, Hae-Gon},
  title     = {Video Scene Segmentation with Genre and Duration Signals},
  booktitle = {International Conference on Learning Representations (ICLR)},
  volume    = {2026},
  pages     = {38453--38479},
  year      = {2026},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2026/file/40dafa6e0b8dbfb9f86272b52cc08a5d-Paper-Conference.pdf}
}

@inproceedings{song2024moviechat,
  title     = {MovieChat: From Dense Token to Sparse Memory for Long Video Understanding},
  author    = {Song, Enxin and Chai, Wenhao and Wang, Guanhong and others},
  booktitle = {CVPR},
  year      = {2024}
}

@inproceedings{mun2022bassl,
  title     = {BaSSL: Boundary-aware Self-Supervised Learning for Video Scene Segmentation},
  author    = {Mun, Jonghwan and Shin, Minchul and Han, Gunsu and Lee, Sangho and
               Ha, Sungsu and Lee, Joonseok and Kim, Eun-sol},
  booktitle = {ACCV},
  year      = {2022}
}
```

## License

| what | license |
|---|---|
| code in `tools/` and the documentation | [MIT](LICENSE) |
| annotations and metadata in `data/` and `annotations/` | [CC BY 4.0](LICENSE-DATA) |
| **the MovieChat-1K videos** | **not covered, not distributed here** |

**This repository contains no video.** The annotations are integer frame and shot indices;
they carry no frames, audio or subtitles from the source material. The `.mp4` files they
refer to come from [MovieChat-1K](https://huggingface.co/datasets/Enxin/MovieChat-1K_train)
and remain subject to the rights of their respective copyright holders and to the
MovieChat-1K authors' terms, including the access conditions of the gated train repository.
MovieChat-1K declares no license on the Hugging Face Hub, so it is your responsibility to
confirm that your intended use of the videos is lawful. Do not redistribute the videos or
extracted keyframes under the licenses above.

See [LICENSE-DATA](LICENSE-DATA) for the full statement.

## Acknowledgements

Built on [MovieChat-1K](https://huggingface.co/datasets/Enxin/MovieChat-1K_train),
[PySceneDetect](https://www.scenedetect.com/) and
[BaSSL](https://github.com/kakaobrain/bassl).

# MovieChat-SSeg - entry points. Override any variable, e.g. `make keyframes WORKERS=16`.

VIDEOS      ?= ./videos
FRAMES      ?= ./240P_frames
SHOT        ?= data/shot
SCENE       ?= data/scene
META        ?= data/metadata
ANNO        ?= annotations/bassl
LABELS      ?= ./raw_labels
WORKERS     ?= 8
HEIGHT      ?= 240
PY          ?= python

.PHONY: help all download verify verify-hashes keyframes shots scene-labels anno anno-types validate stats clean-generated

all: anno-types stats validate

help:
	@echo "make anno-types    build the BaSSL ndjson from data/ (run this first, seconds)"
	@echo "make download      fetch the 1000 videos into $(VIDEOS)  (~137 GB, gated)"
	@echo "make verify        check $(VIDEOS) against the manifest (size)"
	@echo "make verify-hashes same, with sha256 (slow)"
	@echo "make keyframes     3 keyframes per shot from $(SHOT) into $(FRAMES)"
	@echo "make shots         re-run shot detection with PySceneDetect (does NOT match $(SCENE))"
	@echo "make scene-labels  raw label json -> $(SCENE), $(SHOT), video_meta.csv"
	@echo "make anno          only the combined $(ANNO)/anno.test.ndjson"
	@echo "make validate      release integrity check + checksums"
	@echo "make stats         regenerate $(META)/stats.json and the markdown table"
	@echo "make all           anno-types + stats + validate"

download:
	$(PY) tools/download_moviechat1k.py --manifest $(META)/video_manifest.json \
	--dest $(VIDEOS) --workers $(WORKERS)

verify:
	$(PY) tools/verify_moviechat1k.py --manifest $(META)/video_manifest.json \
	--dir $(VIDEOS) --ids $(META)/video_ids.txt

verify-hashes:
	$(PY) tools/verify_moviechat1k.py --manifest $(META)/video_manifest.json \
	--dir $(VIDEOS) --check sha256 --workers $(WORKERS) --resume

keyframes:
	$(PY) tools/get_keyframes.py --shot-dir $(SHOT) --videos-dir $(VIDEOS) \
	--frames-dir $(FRAMES) --resize-height $(HEIGHT) --workers $(WORKERS)

shots:
	$(PY) tools/shot_detect.py --videos-dir $(VIDEOS) --shot-dir ./shot_pyscenedetect \
	--frames-dir $(FRAMES) --resize-height $(HEIGHT) --workers $(WORKERS)

scene-labels:
	$(PY) tools/extract_scene_labels.py --label-dir $(LABELS) --out-dir $(SCENE) \
	--shots-out-dir $(SHOT) --meta-out $(META)/video_meta.csv

anno:
	$(PY) tools/make_bassl_anno.py --scene-dir $(SCENE) --shot-dir $(SHOT) --out-dir $(ANNO)

anno-types:
	$(PY) tools/make_bassl_anno.py --scene-dir $(SCENE) --shot-dir $(SHOT) --out-dir $(ANNO) \
	--type all movie documentary tvseries --type-csv $(META)/video_type.csv

validate:
	$(PY) tools/validate_release.py --write-checksums

stats:
	$(PY) tools/dataset_stats.py

clean-generated:
	rm -f $(META)/stats.json data/SHA256SUMS
	rm -rf $(ANNO)
	rm -f *_summary.csv moviechat1k_verify_report.csv redownload_failed.sh

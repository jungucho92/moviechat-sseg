# data/scene

1000 files, one `<video_id>.txt` per video. Inclusive **shot id** ranges, one scene per
line, forming a complete partition of that video's shot sequence.

See `../../docs/FORMATS.md` §2. To turn these into a BaSSL-format training file, run
`make anno-types` from the repository root.

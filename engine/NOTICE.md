# Vendored lip-reading engine

The folders `configs/`, `espnet/` and `pipelines/` are an unmodified copy of the inference code from
https://github.com/amanvirparhar/chaplin (MIT, see `LICENSE-chaplin-MIT`), which in turn is built on
Auto-AVSR / "Visual Speech Recognition for Multiple Languages" (Pingchuan Ma et al., Imperial College London)
and ESPnet. Source-file headers in those folders state Apache 2.0 for the Imperial College London code.

Model weights are NOT included. `scripts/download_weights.py` downloads them (see README for licence notes).

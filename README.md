# LipSync AI – Blur-Aware Visual Speech Recognition (in progress)

## Status
| Phase | State |
|---|---|
| 3 Video input / frame extraction | done, unit-tested |
| 4 Face + mouth extraction (MediaPipe FaceMesh) | done; tested for no-face/gap handling, **needs your check on real faces** |
| 6 Blur detection (full frame + mouth ROI, calibratable) | done, unit-tested |
| 7 Adaptive enhancement (CLAHE / unsharp / denoise / bicubic; severe blur untouched) | done, unit-tested; Real-ESRGAN not wired |
| 9 WER / CER / experiment runner (speaker-leakage check) | done, unit-tested; no results yet (needs model + dataset) |
| 2/5 Pretrained VSR model + recognition | **wired** (Auto-AVSR visual-only, LRS3). Face detection + alignment + normalisation tested on a real portrait; **end-to-end transcription not yet verified: needs you to download the weights** |
| 8 Streamlit dashboard (7 pages, dark theme) | done; every page renders in automated tests; upload/live flows need a real face video + webcam check on your machine |

## Setup (Windows, VS Code)
    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt     # use `python -m pip`, not pip.exe
    python -m pytest tests -q

Blur thresholds are uncalibrated defaults: call `BlurDetector.calibrate(scores_from_clear_footage)`.

## Run
    python -m streamlit run app.py

Recognition shows "Model not loaded" until a real checkpoint + `models/adapter.py` exist (next phase).

## Model setup (local, once)
The model is Auto-AVSR / *Visual Speech Recognition for Multiple Languages* (mpc001), visual-only, trained on LRS3
(paper-reported 19.1% WER with its language model, on clean studio-style LRS3 clips; expect much worse on webcam video).
**Licence: research / private study only. No commercial use.**

    python -m pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-model.txt
    python scripts/setup_vsr.py          # clones the code into third_party/ and lists missing weight files

Download from the Google Drive links in the repo's README (section "AutoAVSR models", LRS3):
the *Visual-only* model (891 MB) and the *Language model* (191 MB), unzip into `third_party/.../benchmarks/LRS3/`.
Re-run `python scripts/setup_vsr.py` until it reports all files present.

Faster on CPU: set `LIPSYNC_VSR_CONFIG=LRS3_V_WER32.3` (186 MB model) and/or `LIPSYNC_BEAM=5`.
Needs Python 3.11 (the model code uses `distutils`, removed in 3.12). The hosted Streamlit Cloud demo does not include the model.

## What to expect
Works best: one person, frontal face, good light, short sentences, normal-pace speech, English.
Preprocessing mirrors the original (25 fps, mean-face alignment, 88x88 gray), so frame rate and a frontal face matter.

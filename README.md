# LipSync AI – Blur-Aware Visual Speech Recognition (in progress)

## Status
| Phase | State |
|---|---|
| 3 Video input / frame extraction | done, unit-tested |
| 4 Face + mouth extraction (MediaPipe FaceMesh) | done; tested for no-face/gap handling, **needs your check on real faces** |
| 6 Blur detection (full frame + mouth ROI, calibratable) | done, unit-tested |
| 7 Adaptive enhancement (CLAHE / unsharp / denoise / bicubic; severe blur untouched) | done, unit-tested; Real-ESRGAN not wired |
| 9 WER / CER / experiment runner (speaker-leakage check) | done, unit-tested; no results yet (needs model + dataset) |
| 2/5 Pretrained VSR model + recognition | **not done** – `modules/recognition.py` raises `ModelUnavailableError`, never fake text |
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

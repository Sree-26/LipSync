# LipSync Live

Silent lip reading for everyday sentences, running on your own laptop (CPU only, no GPU needed).
Two ways to use it:

* `run_live.py`: webcam window. Press SPACE, silently say a sentence, press SPACE again. The text appears on the video a few seconds later.
* `run_web.py`: a web page (silent-film theatre design). Record from the webcam or upload a clip, press **Roll the reel**, read the words on a title card.

The brain is a pretrained model (Auto-AVSR, trained on LRS3 TED-talk video). Its authors report about 19% word error rate on that
benchmark. That is the best case: clear, front-facing speakers. Expect more mistakes on a webcam.

## Setup (Windows)

1. Install **Python 3.11** from python.org (tick "Add to PATH").
2. In this folder, open a terminal and run:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_weights.py
python check.py
```

`download_weights.py` fetches about 1 GB. `check.py` tells you exactly what is wrong if something is. Do not skip it.
The pinned versions in `requirements.txt` matter: the engine needs an older MediaPipe than the newest one.

## Run

```
python run_live.py
python run_web.py
```

## Getting good results

* Face the camera, whole face visible, lit from the front (a window in front of you, not behind).
* Keep your head still and speak at a natural pace, silently but with real mouth movements. Don't whisper-exaggerate.
* One sentence per take, roughly 2 to 10 seconds. Very short takes (a single word) read badly.
* Sentences with common words work best. Names and rare words usually come out wrong.

## Speed

The model runs on the CPU, so a take is read after you stop, not word by word. `python check.py --clip yourvideo.mp4` times a real
reading on your machine. If it is too slow: `python run_live.py --fps 16` (fewer frames, faster, probably a little less accurate)
or `--threads N`. Defaults: 25 fps, 320x240, grayscale.

## Optional: AI clean-up of the text

The raw output is ALL CAPS and sometimes contains a wrong word. By default the app only fixes capitals and the full stop.
To let a small local language model also repair words that don't fit the sentence:

```
# install Ollama from ollama.com, then:
ollama pull qwen3:4b
pip install ollama
python run_live.py --llm qwen3:4b
```

On a CPU this adds seconds per take. If Ollama is not running, the app says so and falls back to the simple clean-up.

## Project layout

```
run_live.py          webcam app          lipsync/engine.py       wraps the pretrained model
run_web.py           web app             lipsync/clip.py         recording, frame timing, video clean-up
check.py             health check        lipsync/transcriber.py  background reader so the camera never freezes
scripts/download_weights.py              lipsync/postprocess.py  text clean-up (+ optional Ollama)
engine/              vendored model code lipsync/webui.py, theme.py   the web design
tests/               python -m pytest tests
```

## Limits (please state these in your report)

* Lip reading is ambiguous: many sounds look identical on the lips. Some wrong words are unavoidable.
* Accuracy drops with side views, poor light, beards or hands covering the mouth, and fast or mumbled speech. English only.
* It reads silent speech from video. It is not a sign-language translator, and it should support captions and interpreters, never replace them.
* The webcam video stays on your computer unless you use `run_web.py --share`.

## Credits and licences

`engine/` is an unmodified copy of the inference code from github.com/amanvirparhar/chaplin (MIT), built on Auto-AVSR
(Ma et al., Imperial College London) and ESPnet; see `engine/NOTICE.md`. The model weights are downloaded from a third-party
Hugging Face account, and the model was trained on the LRS3 dataset. Check the dataset and model terms before using this
beyond coursework or personal projects. Cite the Auto-AVSR paper in your report.

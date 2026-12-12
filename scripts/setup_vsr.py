"""Clones the Auto-AVSR visual speech recognition code and checks which weight files are present.
It does NOT download weights (they are 186-891 MB on Google Drive); it tells you exactly what to fetch."""
import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import CONFIG

URL = "https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages"
repo = Path(CONFIG.model.repo_dir)

if not repo.is_dir():
    repo.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning {URL} -> {repo}")
    subprocess.check_call(["git", "clone", "--depth", "1", URL, str(repo)])
else:
    print(f"Repo already present: {repo}")

name = CONFIG.model.config_name
need = {
    "model weights": f"benchmarks/LRS3/models/{name}/model.pth",
    "model config": f"benchmarks/LRS3/models/{name}/model.json",
    "language model weights (optional, improves accuracy)": "benchmarks/LRS3/language_models/lm_en_subword/model.pth",
    "language model config (optional)": "benchmarks/LRS3/language_models/lm_en_subword/model.json",
}
ok = True
for label, rel in need.items():
    p = repo / rel
    print(("[ok]      " if p.is_file() else "[MISSING] ") + f"{label}: {p}")
    ok &= p.is_file() or "optional" in label
print("\nLICENCE: this model is for research / private study only (see the repo's LICENSE). No commercial use.")
if not ok:
    print(f"\nDownload the '{name}' visual-only model (and the English language model) from the Google Drive links in\n"
          f"{URL}#autoavsr-models and unzip so the files above exist. Then re-run this script.")
    sys.exit(1)
print("\nAll required files present. Start the app: python -m streamlit run app.py")

"""Write notebooks/kaggle.ipynb: clone, install, run the full pipeline, publish to the Hub (CPU only)."""
import json
from pathlib import Path

REPO = "https://github.com/sanjana-singamsetty/anomaly-detector"
cells = [
    ("markdown", "# anomaly-detector: reproduce and release\n\nCPU notebook. Internet on. Add the secret `HF_TOKEN` "
                 "(Add-ons → Secrets) only if you want to publish. Every number is recomputed here from the raw data."),
    ("code", f"!git clone --depth 1 {REPO}\n%cd anomaly-detector"),
    ("code", "!pip install -q -r requirements.lock.txt && pip install -q -e . --no-deps"),
    ("code", "!python -m pytest -q"),
    ("code", "# download (~0.5 GB) -> prepare -> evaluate -> nab -> check-labels -> demo -> models -> report\n"
             "!anomaly-detector all"),
    ("code", "!python -m pytest -q -m data\nprint(open('reports/REPORT.md').read()[:6000])"),
    ("code", "!python release/publish_hf.py --dry-run"),
    ("code", "import os\ntry:\n    from kaggle_secrets import UserSecretsClient\n"
             "    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')\nexcept Exception as e:\n"
             "    print('no HF_TOKEN secret, skipping publish:', e)\n"
             "if os.environ.get('HF_TOKEN'):\n    !pip install -q huggingface_hub==0.27.1\n"
             "    !python release/publish_hf.py"),
]
nb = {"cells": [{"cell_type": t, "metadata": {}, "source": s, **({"outputs": [], "execution_count": None} if t == "code" else {})}
                for t, s in cells],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = Path(__file__).resolve().parents[1] / "notebooks" / "kaggle.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)

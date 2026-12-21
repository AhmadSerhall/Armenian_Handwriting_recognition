# Ahmad Serhal and Melissa Karakouzian
"""Prepare the demo and repeat the final evaluation with frozen CNNs."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from scripts.prepare_data import prepare
from scripts.train_hog import DATA, main as fit_hog
from demo.components.model_predictions import MODEL_NAMES, load_predictor
from demo.rankings import live_rankings


def main():
    if Path.cwd() != ROOT:
        raise SystemExit("Run python -m scripts.reproduce from the repository root.")
    torch.set_num_threads(4)
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=DATA.parent) as tmp:
            stage = Path(tmp) / "prepared"
            prepare(Path("data/compressed-dataset"), stage, 42, None)
            stage.rename(DATA)
    mapping = json.loads((DATA / "audit.json").read_text(encoding="utf8"))["class_to_id"]
    fit_hog()
    with np.load(DATA / "test.npz") as data:
        x, y = data["images"], data["labels"]
    scores = {}
    for name in MODEL_NAMES:
        model = load_predictor(name, mapping)
        ranks = live_rankings(model, name, x)
        pred = ranks[:, 0]
        p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        scores[name] = dict(samples=len(y), correct=int((pred == y).sum()),
                            accuracy=float((pred == y).mean()), precision=float(p),
                            recall=float(r), f1=float(f),
                            top3=float((ranks[:, :3] == y[:, None]).any(1).mean()))
    result = json.dumps(scores, indent=2)
    Path("results/main_scores.json").write_text(result, encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()

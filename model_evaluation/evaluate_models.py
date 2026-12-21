# Ahmad Serhal and Melissa Karakouzian
"""Score fixed checkpoints in exactly the prepared test order."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import torch
from model_evaluation.core import (
    build_evaluation_record, canonical, check_selection, digest, evaluate_cnn,
    evaluate_knn, load_regular_test_data, validate_augmented_artifacts,
)
from model_evaluation.tune_knn import OUTPUT
from model_augmentation.train_augmented import ARTIFACTS_DIR, SELECTION_FILE, read_json, write_json
from scripts.cnn_experiments import RUNS, SEEDS


def main():
    torch.set_num_threads(4)
    mapping, selection, x, y = load_regular_test_data()
    letters = sorted(mapping, key=mapping.get)
    valid, reason = validate_augmented_artifacts(ARTIFACTS_DIR, mapping)
    if not valid:
        raise ValueError(reason)
    check_selection(read_json(ARTIFACTS_DIR / "model_metadata.json")["splits"], selection)
    paths = {"cnn": Path("results/cnn_no_augmentation/best_model.pt"),
             "cnn_augmented": ARTIFACTS_DIR / "cnn_augmented.pth"}
    for seed in SEEDS:
        for variant in ("baseline", "augmented"):
            name = f"{variant}_{seed}"
            settings = read_json(RUNS / name / "settings.json")
            check_selection(settings, selection)
            if (canonical(settings["class_mapping"]) != mapping or settings["seed"] != seed
                    or settings["variant"] != variant):
                raise ValueError(f"Mislabeled run {name}")
            paths[name] = RUNS / name / "best.pt"
    tuning = read_json(OUTPUT / "tuning.json")
    check_selection(tuning, selection)
    paths["knn"] = OUTPUT / "knn.joblib"
    if digest(paths["knn"]) != tuning["checkpoint_sha256"]:
        raise ValueError("KNN weights differ from tuning record")
    target = OUTPUT / "metrics"
    target.mkdir(exist_ok=True, parents=True)
    for name, path in paths.items():
        destination = target / f"{name}.json"
        provenance = dict(checkpoint_sha256=digest(path), selection_sha256=digest(SELECTION_FILE),
                          manifest_sha256=selection["manifest_sha256"])
        probabilities = (evaluate_knn if name == "knn" else evaluate_cnn)(path, x)
        result = build_evaluation_record(name, y, probabilities, letters)
        result.update(provenance)
        write_json(destination, result)
        print(name, result["correct"], result["accuracy"], flush=True)


if __name__ == "__main__":
    main()

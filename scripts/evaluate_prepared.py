# Ahmad Serhal and Melissa Karakouzian
"""Compare CNN checkpoints without rebuilding or reshuffling the test split."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import torch
from sklearn.metrics import f1_score
from aybloom.evaluation.metrics import ModelEvaluator
from aybloom.models import ArmenianCNN
from model_augmentation.augmentation import cnn_pixels
from model_augmentation.train_augmented import (
    ARTIFACTS_DIR, DATASET_DIR, SELECTION_FILE, SPLITS, baseline_selection,
    class_mapping, load_split, read_json, write_json,
)
from scripts.cnn_experiments import RUNS, SEEDS

REPORT = Path("reports/prepared_evaluation")


def check_data():
    mapping = class_mapping(DATASET_DIR)
    indices, selection = baseline_selection(DATASET_DIR, SELECTION_FILE)
    seen = set()
    sources = set()
    counts = {}
    for split in SPLITS:
        x, y = load_split(DATASET_DIR, split)
        with (DATASET_DIR / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != len(y):
            raise ValueError(f"Wrong row count in {split}")
        for i, row in enumerate(rows):
            digest = sha256(x[i].numpy().tobytes()).hexdigest()
            if (digest != row["sha256"] or digest in seen or row["source_path"] in sources
                    or int(row["array_index"]) != i or int(row["class_id"]) != int(y[i])
                    or mapping[row["label"]] != int(y[i])):
                raise ValueError(f"Repeated or inconsistent image at {split} row {i}")
            seen.add(digest)
            sources.add(row["source_path"])
        counts[split] = torch.bincount(y).tolist()
        if split == "train" and torch.bincount(y[indices]).tolist() != [160] * 38:
            raise ValueError("Expected the balanced baseline selection")
        if split == "test":
            test = x, y
        del x, y
    return mapping, selection, counts, test


@torch.inference_mode()
def evaluate(path, x, y, letters):
    model = ArmenianCNN(num_classes=len(letters))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    logits = torch.cat([model(cnn_pixels(batch)) for batch in x.split(64)])
    if not torch.isfinite(logits).all():
        raise ValueError("Non-finite model scores")
    predictions = logits.argmax(1)
    metrics = ModelEvaluator().evaluate(y.numpy(), predictions.numpy(), letters).to_dict()
    metrics.update(checkpoint=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
                   correct=int((predictions == y).sum()), samples=len(y),
                   f1_macro=float(f1_score(y.numpy(), predictions.numpy(), average="macro")),
                   top3=float((logits.topk(3).indices == y[:, None]).any(1).double().mean()))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    mapping, selection, counts, test = check_data()
    letters = sorted(mapping, key=mapping.get)
    digest = sha256(SELECTION_FILE.read_bytes()).hexdigest()
    paths = {}
    if args.matched:
        for seed in SEEDS:
            for variant in ("baseline", "augmented"):
                name = f"{variant}_{seed}"
                settings = read_json(RUNS / name / "settings.json")
                if (settings["selection_sha256"] != digest or settings["class_mapping"] != mapping
                        or settings["seed"] != seed or settings["variant"] != variant
                        or settings["manifest_sha256"] != selection["manifest_sha256"]):
                    raise ValueError(f"Mismatched experiment: {name}")
                paths[name] = RUNS / name / "best.pt"
    else:
        metadata = read_json(ARTIFACTS_DIR / "model_metadata.json")
        augmented = ARTIFACTS_DIR / "cnn_augmented.pth"
        if (read_json(ARTIFACTS_DIR / "class_mapping.json") != mapping
                or metadata["splits"]["training_selection_sha256"] != digest
                or metadata["splits"]["manifest_sha256"] != selection["manifest_sha256"]
                or metadata["checkpoint"]["sha256"] != sha256(augmented.read_bytes()).hexdigest()):
            raise ValueError("Original augmented checkpoint does not match this experiment")
        paths = {"baseline": Path("results/cnn_no_augmentation/best_model.pt"),
                 "augmented": augmented}
    REPORT.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name, path in paths.items():
        metrics = evaluate(path, *test, letters)
        write_json(REPORT / f"{name}.json", metrics)
        scores[name] = metrics["accuracy"]
        print(name, metrics["correct"], metrics["samples"], scores[name], flush=True)
    suffixes = [f"_{s}" for s in SEEDS] if args.matched else [""]
    differences = [100 * (scores["augmented" + s] - scores["baseline" + s]) for s in suffixes]
    report = dict(letters=letters, class_counts=counts, manifest_sha256=selection["manifest_sha256"],
                  selection_sha256=digest, accuracy=scores, paired_gain_pp=differences,
                  mean_gain_pp=mean(differences), target_met=mean(differences) >= 5)
    if args.matched:
        report["gain_sample_sd_pp"] = stdev(differences)
        for key in ("baseline", "augmented"):
            values = [scores[key + s] for s in suffixes]
            report[key] = dict(mean=mean(values), sample_sd=stdev(values))
    write_json(REPORT / ("matched.json" if args.matched else "original.json"), report)


if __name__ == "__main__":
    main()

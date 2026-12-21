# Ahmad Serhal and Melissa Karakouzian
"""Produce comparisons only for models scored on the same saved test rows."""
import csv
from pathlib import Path
import sys
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from model_evaluation.visualizations import (
    save_model_comparison, save_confusion_plots, save_training_history_comparison, plt, np,
)
from model_evaluation.error_analysis import analyze
from model_evaluation.core import check_selection, digest
from model_evaluation.tune_knn import OUTPUT
from model_augmentation.train_augmented import ARTIFACTS_DIR, SELECTION_FILE, read_json, write_json
from scripts.cnn_experiments import SEEDS


def compare(records):
    base = records["cnn"]
    selection = read_json(SELECTION_FILE)
    for name, record in records.items():
        check_selection(record, selection)
        if (record["model"] != name or record["expected"] != base["expected"]
                or record["class_names"] != base["class_names"] or len(record["expected"]) != 5040):
            raise ValueError(f"Incompatible evaluation rows for {name}")
    return 100 * (base["accuracy"] - records["knn"]["accuracy"])


def paired_plot(records, plots):
    scores = {name: [100*records[f"{name}_{s}"]["accuracy"] for s in SEEDS]
              for name in ("baseline", "augmented")}
    gains = np.subtract(scores["augmented"], scores["baseline"])
    fig, (ax, diff) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for i, (name, values) in enumerate(scores.items()):
        offset = i * 0.38 - 0.19
        bars = ax.bar(np.arange(4)+offset, values+[mean(values)], 0.38, label=name.title(),
                      color=["#24506a", "#158477"][i])
        ax.errorbar(3+offset, mean(values), yerr=stdev(values), color="black", capsize=4)
        ax.bar_label(bars, labels=[f"{x:.1f}" for x in values]+[""], fontsize=9, padding=2)
    ax.set(title="Test accuracy by seed", ylabel="Accuracy (%)", ylim=(0, 105),
           xticks=range(4), xticklabels=[*map(str, SEEDS),"Mean ± SD"])
    ax.legend(loc="lower left")
    bars = diff.bar([*map(str, SEEDS),"Mean"], [*gains, mean(gains)],
                    color=["#b34b32" if g < 0 else "#158477" for g in [*gains, mean(gains)]])
    diff.axhline(0, color="#465263", linewidth=1)
    diff.axhline(5, color="#24506a", ls="--", label="Five-point target")
    diff.bar_label(bars, fmt="%+.2f", padding=3)
    diff.set(title="Effect of augmentation", ylabel="Change in percentage points",
             ylim=(min(-1,min(gains)-3),max(7,max(gains)+3)))
    diff.legend()
    fig.savefig(plots / "augmentation.png", dpi=160)
    plt.close(fig)
    return dict(seeds=list(SEEDS), accuracy_percent=scores, gain_pp=gains.tolist(),
                mean_gain_pp=mean(gains), sample_sd_pp=stdev(gains))


def main():
    from matplotlib import font_manager
    font = Path("C:/Windows/Fonts/sylfaen.ttf")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
        plt.rcParams["axes.unicode_minus"] = False
    names = ["knn", "cnn", "cnn_augmented"]
    runs = names + [f"{v}_{s}" for s in SEEDS for v in ("baseline","augmented")]
    records = {n: read_json(OUTPUT / "metrics" / f"{n}.json") for n in runs}
    advantage = compare(records)
    plots = OUTPUT / "plots"
    plots.mkdir(exist_ok=True)
    for model in names:
        save_confusion_plots(records[model], plots)
        analyze(records[model], OUTPUT / "reports")
    save_model_comparison([records[n] for n in names], plots)
    history = read_json(Path("results/cnn_no_augmentation/metrics.json"))["history"]
    aug = read_json(ARTIFACTS_DIR / "training_history.json")
    histories = {"CNN": {}, "Augmented CNN": {}}
    for split in ("train", "validation"):
        for metric in ("loss", "accuracy"):
            key = f"{split}_{metric}"
            histories["CNN"][key] = [item[metric] for item in history[split]]
            histories["Augmented CNN"][key] = aug[key.replace("validation_", "val_")]
    save_training_history_comparison(histories, plots)
    paired = paired_plot(records, plots)
    write_json(OUTPUT / "comparison.json", dict(cnn_advantage_pp=advantage, matched=paired))
    columns = ["model","num_samples","correct","accuracy","precision_macro","recall_macro",
               "f1_macro","precision_weighted","recall_weighted","f1_weighted","top3_accuracy"]
    with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records.values())
    print(f"CNN advantage {advantage:.2f} points. Mean augmentation gain {paired['mean_gain_pp']:+.2f} points.")


if __name__ == "__main__":
    main()

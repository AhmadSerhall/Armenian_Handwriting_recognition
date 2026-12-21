# Ahmad Serhal and Melissa Karakouzian
"""Explore the archived Mashtots experiments independently of live demo weights."""

import json
from hashlib import sha256
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from demo.rankings import live_rankings

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "model_evaluation/prepared"
DATA = ROOT / "data/processed/mashtots_uppercase_38"
MODELS = {"knn": "Tuned k-NN", "cnn": "Standard CNN", "cnn_augmented": "Augmented CNN"}
SEEDS = (42, 123, 2026)
COLORS = ["#153d80", "#bb1733", "#d78212"]
SCORES = {"Accuracy": "accuracy", "Macro precision": "precision_macro",
          "Macro recall": "recall_macro", "Macro F1": "f1_macro",
          "Weighted F1": "f1_weighted", "Top 3": "top3_accuracy"}


def validate_runs(runs, letters):
    reference = runs["cnn"]
    for key, run in runs.items():
        if (run["class_names"] != letters or
                any(run[field] != reference[field] for field in
                    ("expected", "manifest_sha256", "selection_sha256"))):
            raise ValueError(f"Incompatible split or class order in {key}")
        matrix = np.asarray(run["confusion_matrix"])
        if (matrix.shape != (len(letters), len(letters)) or
                matrix.sum() != run["num_samples"] or
                not np.isclose(matrix.trace() / matrix.sum(), run["accuracy"])):
            raise ValueError(f"Inconsistent confusion matrix in {key}")


@st.cache_data
def load_runs(letters, modified):
    keys = list(MODELS) + [f"{variant}_{seed}" for seed in SEEDS
                           for variant in ("baseline", "augmented")]
    runs = {k: json.loads((ARCHIVE / "metrics" / f"{k}.json").read_text(encoding="utf8"))
            for k in keys}
    validate_runs(runs, letters)
    return runs


def seed_scores(runs):
    return pd.DataFrame({
        "Standard": [runs[f"baseline_{s}"]["accuracy"] for s in SEEDS],
        "Mild augmentation": [runs[f"augmented_{s}"]["accuracy"] for s in SEEDS],
    }, index=pd.Index([str(s) for s in SEEDS], name="Seed"))


def bars(frame, label):
    data = frame.reset_index().melt(label, var_name="Series", value_name="Score")
    chart = alt.Chart(data).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X(f"{label}:N", sort=list(frame.index), axis=alt.Axis(labelAngle=0)),
        xOffset="Series:N",
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format=".0%")),
        color=alt.Color("Series:N", scale=alt.Scale(range=COLORS), legend=alt.Legend(orient="top")),
        tooltip=[label, "Series", alt.Tooltip("Score:Q", format=".2%")])
    st.altair_chart(chart.properties(height=300), width="stretch")


def overview(runs):
    scores = pd.DataFrame({name: {title: runs[k][field] for title, field in SCORES.items()}
                           for k, name in MODELS.items()}).rename_axis("Metric")
    metric = st.selectbox("Compare by", list(SCORES))
    bars(scores.loc[[metric]], "Metric")
    st.dataframe(scores.T.map(lambda x: f"{x:.2%}"), width="stretch")
    st.caption("Precision measures how often a prediction is right. Recall measures how many "
               "true examples were found. F1 balances both. Macro gives every letter equal "
               "weight. Weighted F1 accounts for class size. Top 3 includes any of three guesses.")
    st.download_button("Download scores", scores.T.to_csv(), "aybloom_scores.csv", "text/csv")
    st.subheader("How the models work")
    st.markdown("""
**Tuned k-NN** compares 4,096 pixel values with training examples. The nine closest
images vote by inverse Euclidean distance. Shifting a letter can change many pixel distances.

**Standard CNN** learns stroke patterns with three convolution blocks, pooling and a
dense classifier. It chooses among 38 letters. Validation accuracy selects the checkpoint.

**Augmented CNN** uses the same network with random geometric changes and noise
during training. The test images stay unchanged. The Seeds view examines a milder policy.
""")


def matrix_frame(run):
    names = run["class_names"]
    counts = pd.DataFrame(run["confusion_matrix"], index=names, columns=names)
    cells = counts.rename_axis("Actual").reset_index().melt(
        "Actual", var_name="Predicted", value_name="Count")
    cells["Share"] = cells.Count / cells.groupby("Actual").Count.transform("sum")
    return cells


def errors(runs):
    key = st.selectbox("Inspect model", list(MODELS), format_func=MODELS.get, index=1)
    run = runs[key]
    names = run["class_names"]
    cells = matrix_frame(run)
    field = st.radio("Cell value", ["Count", "Share"], horizontal=True)
    if st.checkbox("Hide correct predictions"):
        cells = cells[cells.Actual != cells.Predicted]
    chart = alt.Chart(cells).mark_rect().encode(
        x=alt.X("Predicted:N", sort=names, axis=alt.Axis(labelAngle=0, labelOverlap=False)),
        y=alt.Y("Actual:N", sort=names),
        color=alt.Color(f"{field}:Q", scale=alt.Scale(scheme="blues"),
                        legend=alt.Legend(format=".0%" if field == "Share" else "d")),
        tooltip=["Actual", "Predicted", "Count", alt.Tooltip("Share:Q", format=".2%")])
    st.altair_chart(chart.properties(height=520), width="stretch")
    st.caption("Hover over a cell for counts and the share of that actual letter. "
               "The diagonal represents correct predictions.")
    st.subheader("Explore real mistakes")
    pairs = cells[(cells.Actual != cells.Predicted) & (cells.Count > 0)].sort_values(
        "Count", ascending=False)
    options = {(row.Actual, row.Predicted): f"{row.Actual} → {row.Predicted} · {row.Count} errors"
               for row in pairs.itertuples()}
    if not options:
        st.info("No misclassifications recorded.")
        return
    pair = st.selectbox("Actual → predicted", list(options), format_func=options.get,
                        key=f"pair_{key}")
    true, guess = map(names.index, pair)
    rows = np.flatnonzero((np.array(run["expected"]) == true) &
                          (np.array(run["predicted"]) == guess))
    rows = np.flatnonzero((np.array(run["expected"]) == true) &
                          (np.array(run["predicted"]) == guess))
    recovered = sum(true in run["top3"][i] for i in rows)
    st.write(f"The correct letter appeared in the top three for {recovered} of {len(rows)} errors in this pair.")
    try:
        images = test_images(run["manifest_sha256"]["test"], tuple(run["expected"]),
                             (DATA / "test.npz").stat().st_mtime_ns)
    except (OSError, KeyError, ValueError) as exc:
        st.markdown(f"**Representative errors · {MODELS[key]}**")
        st.caption(f"{exc} Showing the archived model gallery across all pairs.")
        example = ARCHIVE / "reports" / f"{key}_representative_errors.png"
        if example.is_file():
            st.image(str(example), width="stretch")
        else:
            st.warning(f"Missing {example.name}")
        return
    with st.container(horizontal=True):
        for i in rows[:6]:
            rank = run["top3"][i]
            caption = f"Target #{rank.index(true)+1}" if true in rank else "Outside top 3"
            st.image(1 - images[i], width=115, caption=f"Row {i} · {caption}")


@st.cache_resource
def test_images(digest, expected, modified):
    if sha256((DATA / "test.csv").read_bytes()).hexdigest() != digest:
        raise ValueError("Test manifest mismatch.")
    with np.load(DATA / "test.npz", allow_pickle=False) as data:
        if not np.array_equal(data["labels"], expected):
            raise ValueError("Test labels differ.")
        return data["images"]


def experiments(runs):
    delta = runs["cnn_augmented"]["accuracy"] - runs["cnn"]["accuracy"]
    st.subheader("Original augmentation")
    st.write(f"Accuracy change against the standard CNN was **{delta*100:+.2f} percentage points**.")
    curve = st.radio("Training and validation", ["Accuracy", "Loss"], horizontal=True)
    path = ARCHIVE / "plots" / f"training_{curve.lower()}_comparison.png"
    if path.is_file():
        st.image(str(path), width="stretch")
    else:
        st.warning(f"Missing archived curve {path.name}")
    st.subheader("Mild augmentation · paired seeds")
    st.caption("Separate five-epoch runs with the same training rows. Each pair shares a seed.")
    table = seed_scores(runs)
    bars(table, "Seed")
    table["Change (pp)"] = 100 * (table.iloc[:, 1] - table.iloc[:, 0])
    mean, deviation = table.mean(), table.std()
    table.loc["Mean"] = mean
    table.loc["Sample SD"] = deviation
    st.dataframe(table.style.format({"Standard": "{:.2%}", "Mild augmentation": "{:.2%}",
                                     "Change (pp)": "{:.2f}"}), width="stretch")
    st.write(f"Mean change **{mean.iloc[2]:+.2f} points**. "
             f"Augmentation improved {sum(table.iloc[:3, 2] > 0)} of 3 runs. "
             "Three seeds provide limited evidence about repeatability.")


def letters_and_data(runs):
    names = runs["cnn"]["class_names"]
    chart = pd.DataFrame({name: runs[k]["per_character_accuracy"]
                          for k, name in MODELS.items()}).loc[names].rename_axis("Letter")
    st.subheader("Per-character accuracy")
    selection = st.multiselect("Focus on letters (leave empty for all)", names)
    bars(chart.loc[selection or names], "Letter")
    counts = pd.read_csv(DATA / "class_counts.csv").set_index("label").loc[names]
    splits = counts[["train", "validation", "test"]]
    st.subheader("Local Mashtots dataset · class distribution")
    st.write(f"**{counts.retained.sum():,}** images retained from **{counts.candidates.sum():,}** "
             f"candidates across {len(names)} classes.")
    st.caption(" · ".join(f"{k.title()} {v:,}" for k, v in splits.sum().items()))
    st.bar_chart(splits, color=COLORS, stack=True)
    st.caption("The experiments used 160 training images per class. Local split membership may differ from the archive.")
    st.dataframe(splits, width="stretch")


def insights_page(letters):
    st.title("Model Insights")
    st.caption("Archived Mashtots experiments · Live recognition uses different CNN checkpoints.")
    try:
        runs = load_runs(letters, tuple(sorted((p.name, p.stat().st_mtime_ns)
                         for p in (ARCHIVE / "metrics").glob("*.json"))))
        st.write(f"**{runs['cnn']['num_samples']:,} shared test images** · 6,080 training examples "
                 "per model. Writer IDs were unavailable, so these scores do not measure unseen writers.")
        views = {"Overview": overview, "Confusion & errors": errors,
                 "Training & seeds": experiments, "Letters & data": letters_and_data,
                 "Volunteer evaluation": volunteer_view}
        view = st.radio("View", list(views), horizontal=True, label_visibility="collapsed")
        views[view](runs)
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Cannot display these experiment artifacts. {exc}")


def live_scores(model, name, images, labels):
    order = live_rankings(model, name, images)
    return (order[:, 0] == labels).mean(), (order[:, :3] == labels[:, None]).any(1).mean()


def volunteer_view(runs):
    from demo.components.model_predictions import MODEL_PATHS, load_predictor
    from model_evaluation.unseen_writer_test import external_data

    st.subheader("Volunteer evaluation · live models")
    st.caption("These are separate from the archived experiments. Each writer code represents "
               "a collection, possibly from a returning person. Only aggregate scores are shown.")
    st.write("HOG + k-NN compares local stroke directions. The original k-NN compares raw pixels.")
    root = ROOT / "data/volunteers"
    if not any(root.glob("W*/*/*.png")):
        st.info("No volunteer drawings yet.")
        return
    x, y, writers = external_data(root)
    st.write(f"**{len(y)} drawings** · {len(set(writers))} writer codes · {len(set(y))} letters represented")
    st.caption("Small or incomplete collections are exploratory. Local test images may overlap "
               "earlier training sets. A difference here cannot establish a generalization gap.")
    if not st.button("Evaluate current checkpoints", type="primary"):
        return
    mapping = dict(zip(runs["cnn"]["class_names"], range(38)))
    rows = []
    with np.load(DATA / "test.npz") as archive:
        images, labels = archive["images"], archive["labels"]
    for name, path in MODEL_PATHS.items():
        if not path.exists():
            st.warning(f"{name} missing · {path.relative_to(ROOT)}")
            continue
        with st.spinner(f"Evaluating {name}…"):
            model = load_predictor(name, mapping)
            digest = sha256(path.read_bytes()).hexdigest()
            original = next((k for k in MODELS if runs[k]["checkpoint_sha256"] == digest), None)
            test, _ = live_scores(model, name, images, labels)
            score, top = live_scores(model, name, x.numpy(), y)
            rows.append({"Model": name, "Local test": f"{test:.2%}", "Volunteer": f"{score:.2%}",
                         "Volunteer top 3": f"{top:.2%}", "Change (pp)": round(100*(score-test), 2),
                         "Archived weights": MODELS.get(original, "Separate run"),
                         "SHA-256 prefix": digest[:12]})
    st.dataframe(rows, hide_index=True)

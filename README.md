<!-- Ahmad Serhal and Melissa Karakouzian -->
# Aybloom

**Armenian handwriting recognition**

Programming for AI & Machine Learning · Ahmad Serhal and Melissa Karakouzian

Draw an Armenian capital, upload a photo of one letter, or pick a labeled example. Aybloom shows the three most likely letters and lets you compare the same handwriting across three models.

[Project report](submission/Aybloom-report.pdf) · [Talk slides](submission/Aybloom-slides.pdf) · [Datasheet](DATASHEET.md) · [Archived experiments](model_evaluation/prepared/report.md)

![Aybloom compares three predictions for the same drawing](src/assets/readme/RecognizeComparison.png)

## Run from a fresh clone

Use 64-bit Python 3.13. Run these commands from the repository root in Windows PowerShell. The environment stays inside the project. No API key or GPU is required.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.reproduce
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run demo/app.py
```

Open [localhost:8501](http://localhost:8501). For later launches, repeat only the last command. If a model is unavailable, check that the files in `submission/models/` are present and the experiment finished successfully.

## Repeat the main experiment

With the environment activated, run one command.

```bash
python -m scripts.reproduce
```

The first run prepares the 33,620 included Mashtots images. Later runs reuse the prepared split. The command fits HOG + k-NN on 23,506 training images, chooses the neighbor count on validation data and evaluates it alongside two fixed CNN checkpoints on 5,040 images. It replaces the generated HOG model and writes `results/main_scores.json` and `results/hog/scores.json`. These files are generated locally and excluded from Git. The command does not retrain the CNNs or read volunteer submissions.

### How to interpret the results

| Experiment | Raw pixel k-NN | HOG + k-NN | Standard CNN | Augmented CNN |
|---|---:|---:|---:|---:|
| Archived study, 6,080 training images per model | 32.64% | — | 80.63% | 68.85% |
| Current demo, local evaluation | — | 71.05% | 96.61%* | 92.40% |

\* The standard demo checkpoint came from an earlier split. Some test images may have been used in training. Treat this as a diagnostic score. The archived study and local evaluation have different manifests and training histories. The difference between the two k-NN scores also includes a change in training set size.

In a separate paired experiment, mild augmentation improved mean accuracy by **0.22 percentage points** over three seeds. Two runs lost accuracy. [See the per-seed results](model_evaluation/prepared/report.md#augmentation-and-variability).

## Try it in class

1. **Recognize** → **Dataset examples** → **Compare all three**. Choose a known letter and inspect each prediction. HOG compares directions of edges. The CNNs learn visual features from examples.
2. **Learn** → **Practice this letter**. Compare a printed letter with real handwriting, then draw it. Only the first prediction counts toward the round score.
3. **Model Insights**. Inspect a confusion matrix and compare training curves. Select a pair of letters to see how often the correct answer made the top three.
4. **Contribute**. With consent, save up to three drawings per letter. Keep the recovery code private. Anyone who has it can open or remove the collection. Personal results are exploratory and stay separate from training.

| Learning from handwriting | Practicing a letter |
|---|---|
| ![Printed and handwritten examples](src/assets/readme/Learn.png) | ![Practice board](src/assets/readme/Practice.png) |

![Model Insights dashboard](src/assets/readme/Insights.png)

## Project guide

| Location | Contents |
|---|---|
| `src/aybloom/` | Preprocessing, CNN, training, inference and evaluation |
| `demo/` | Streamlit pages, drawing pad, HOG features and session progress |
| `scripts/` | Data preparation, experiments and evaluation commands |
| `model_augmentation/` | Training transforms and experiment settings |
| `model_evaluation/prepared/` | Archived scores, charts and error analysis |
| `submission/` | Report, slides and the two CNN checkpoints |
| `tests/` | Tests alongside the two experiment-specific test suites |

## Team contributions

Melissa Karakouzian gathered the full dataset and trained the standard CNN. She also helped with the early interface and built the first Home and Practice prototypes. Ahmad Serhal trained the augmented CNN and HOG + k-NN, redesigned the interface across the application, and built Recognize, Learn, Model Insights and Contribute.

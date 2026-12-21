<!-- Ahmad Serhal and Melissa Karakouzian -->
# Aybloom

**Armenian handwriting recognition**

Programming for AI & Machine Learning · Ahmad Serhal and Melissa Karakouzian

Draw an Armenian capital, upload a photo of one letter, or pick a labeled example. Aybloom shows the three most likely letters and lets you compare the same handwriting across three models.

[Quick start](#run-from-a-fresh-clone) · [App tour](#app-tour) · [Results](#how-to-interpret-the-results) · [Datasheet](DATASHEET.md) · [Archived experiments](model_evaluation/prepared/report.md)

## Home

Start with **Recognize** to see what the models read, or choose **Practice a letter** to write a specific character. The home page gives a quick overview of the project’s 38 Armenian capitals, 33,586 cleaned images and three live models.

![Aybloom home page with shortcuts to recognition and practice and a summary of the dataset](src/assets/readme/Home.png)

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

## App tour

[Home](#home) · [Recognize](#recognize) · [Learn](#learn) · [Practice](#practice) · [Model Insights](#model-insights) · [Contribute](#contribute)

### Recognize

Draw one capital or upload a tightly cropped image on a plain background. Here the Standard CNN ranks **Ը** first with a score of **96.5%**. The two other guesses show which letters the model considered next.

![Standard CNN ranks Ը ahead of Շ and Մ for a drawing on the canvas](src/assets/readme/RecognizeDrawing.png)

#### Compare the same drawing

Choose **Compare all three** to send the same image to each model. Both CNNs pick Ը, while HOG + k-NN picks Օ. The CNNs learn visual patterns from training images. HOG records the directions of edges in small regions, then k-NN uses votes from nearby examples. Those votes and the CNN scores use different scales.

![Two CNNs agree on Ը while HOG + k-NN predicts Օ](src/assets/readme/RecognizeComparison.png)

#### Try a labeled example

Under **Dataset examples → Mashtots dataset**, choose a letter and select **Another example** to see a different handwriting style. All three models recognize Գ here. Expand the nearest training examples to see the nine samples HOG + k-NN found most similar, starting with the closest.

![A handwritten Գ with three matching predictions and nine nearest training samples](src/assets/readme/RecognizeDataset.png)

#### Test your own saved handwriting

After saving a drawing in [Contribute](#contribute), open **Dataset examples → My contributions**. Aybloom checks each prediction against the label you confirmed. Here both CNNs recognize Ա, while HOG + k-NN ranks it second.

![Saved Ա marked as a match for both CNNs and a miss for HOG + k-NN](src/assets/readme/RecognizeContributionImages.png)

### Learn

Compare the printed **Ա (Ayb)** with six examples from the Mashtots training set. Notice how the height and slant of the strokes vary. Select **Show other examples** for another set or **Practice this letter** to try it yourself.

![Printed Ayb beside six handwritten versions of the same letter](src/assets/readme/Learn.png)

Use the arrows to browse in order, or open **Select letter** to jump to any of the 38 capitals. The current choice appears in red.

![Letter picker with Ա highlighted among 38 Armenian capitals](src/assets/readme/LearnSelectLetter.png)

### Practice

Keep the target in view while you draw beside it. If you’re unsure how to write a letter, open **Handwriting examples** beneath the target. Use the eraser or undo a stroke before selecting **Check drawing**.

![Practice canvas with a handwritten Վ on the left and its printed target on the right](src/assets/readme/Practice.png)

The result compares the target with the model’s first choice. Here the Augmented CNN reads **Վ (Vew)** correctly at **45.2%**. Only the first prediction of each round counts toward your score, so you can retry freely, minimize the result or move to the next letter.

![Practice result showing a match for Վ and options to minimize, retry or continue](src/assets/readme/PracticeResult.png)

### Model Insights

The overview compares accuracy, precision, recall, F1 and top-three accuracy on 5,040 shared test images. The Standard CNN led this archived study at **80.63% accuracy**. The chart uses the original pixel-based k-NN and earlier CNN checkpoints. See [the results table](#how-to-interpret-the-results) for the live models.

![Archived accuracy chart and metrics table for the Standard CNN, Augmented CNN and tuned k-NN](src/assets/readme/Insights.png)

#### Which letters get confused?

Read each row as the actual letter and each column as the prediction. Correct answers fall on the diagonal. Select **Hide correct predictions** to spot recurring mistakes, then switch from counts to shares to compare letters with different numbers of examples.

![Standard CNN confusion matrix with actual letters down the side and predictions across the columns](src/assets/readme/Insights2.png)

#### Did augmentation help?

The curves track training and validation accuracy across epochs. In the original experiment, the Standard CNN finished with higher validation accuracy. The separate three-seed experiment tested milder changes to the training images and found a small average gain that varied by run.

![Training and validation accuracy curves for the original CNN experiment with and without augmentation](src/assets/readme/Insights3.png)

### Contribute

With your consent, Aybloom saves labeled drawings locally in `data/volunteers/` for evaluation, separate from training. Keep your recovery code private. Anyone with the code can open or remove your collection.

Choose **Evaluate my handwriting** to test all three models on your saved samples. The example below contains just one drawing, so 100% means one correct prediction.

![Contribution progress and personal evaluation showing two correct first choices on one drawing](src/assets/readme/Contribute.png)

#### Review your collection

Open **My saved handwriting** to filter drawings by letter or remove a sample. The alphabet grid tracks up to three drawings per letter, for a maximum of 114. Here **Ա 1/3** means one Ayb is saved and there’s room for two more.

![Saved Ayb drawing with a Remove button and a grid showing progress for each letter](src/assets/readme/Contribute2.png)

## Project guide

| Location | Contents |
|---|---|
| `src/aybloom/` | Preprocessing, CNN, training, inference and evaluation |
| `demo/` | Streamlit pages, drawing pad, HOG features and session progress |
| `scripts/` | Data preparation, experiments and evaluation commands |
| `model_augmentation/` | Training transforms and experiment settings |
| `model_evaluation/prepared/` | Archived scores, charts and error analysis |
| `submission/models/` | Saved checkpoints for both CNNs |
| `tests/` | Tests alongside the two experiment-specific test suites |

## Team contributions

Melissa Karakouzian gathered the full dataset and trained the standard CNN. She also helped with the early interface and built the first Home and Practice prototypes. Ahmad Serhal trained the augmented CNN and HOG + k-NN, redesigned the interface across the application, and built Recognize, Learn, Model Insights and Contribute.

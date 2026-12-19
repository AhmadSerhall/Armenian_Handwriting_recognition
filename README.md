# ArmScribe

ArmScribe recognizes one handwritten Armenian capital at a time. It uses the 38 labels in `data/processed/mashtots_uppercase_38/audit.json`. In this mapping ՈՒ is one class and ԵՎ is excluded.

Read the [model comparison](model_evaluation/prepared/report.md) for the tuned KNN and CNN results. See [evaluation commands](model_evaluation/README.md) to reproduce them.

## Run the demo

Open PowerShell in the project folder. These commands use the existing Python installation on Melissa's computer. On another machine, point `$py` at the interpreter with the dependencies in `requirements.txt`.

```powershell
$py = "$env:LOCALAPPDATA\Python\pythoncore-3.14-64\python.exe"
$env:PYTHONPATH = "src;."
& $py -m streamlit run demo/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Draw a letter and click **Check drawing**, or upload a tightly framed image of one letter on a plain background. The drawing pad needs Streamlit components v2. Upload works without the pad. The demo reads `results/cnn_no_augmentation/best_model.pt` and the mapping in the prepared audit. Keep both files when transferring the demo. The three scores are softmax probabilities. The model always chooses among its 38 letters, even for unrelated shapes.

## Reproduce the CNN comparison

Use the same PowerShell session after stopping the demo. The prepared arrays, CSV files and original training selection must be present. See [the datasheet](DATASHEET.md) before rebuilding any data.

```powershell
& $py -m pytest tests model_augmentation/tests model_evaluation/tests -p no:cacheprovider
& $py -m scripts.evaluate_prepared
& $py -m scripts.check_drawings
& $py -m scripts.cnn_experiments
& $py -m scripts.evaluate_prepared --matched
```

The first evaluation uses the original baseline and augmented checkpoints. The matched experiment trains two models per seed on CPU and reuses completed runs with matching settings. Each completed folder in `results/matched_cnn` contains the best weights, settings and training history. Temporary folders are never evaluated. The last command requires all six runs. Both evaluations check the CSV fingerprints, array contents, labels and exact duplicates before scoring. Each evaluation refreshes its own JSON summaries.

Use [the CNN report](reports/prepared_evaluation/cnn_report.md) and the JSON files next to it for the 5,040-image test set. The separate 5,043-image comparison uses a different partition and should be excluded from this experiment. Keep the prepared data, original checkpoints, training selection and matched run folders with the project when reproducing the results.

## Practice and independent handwriting

Practice shows a target letter and scores the first attempt. Use Next letter for a new round. Recognition and practice do not save drawings.

In Volunteer mode, read the notice and let the writer decide whether to participate. Ask them to keep their anonymous code. Use one session per person and choose Start another writer between participants. Select the target, draw it, click Check drawing, confirm the displayed label and save. Aim for three samples per letter, 114 per person. Avoid names, signatures and other identifying information. Review the drawings before evaluation.

Keep the models fixed and run `& $py -m model_evaluation.unseen_writer_test`. Follow the [evaluation instructions](model_evaluation/README.md) for the private results. Keep volunteer files separate from training and out of the submission. Remove a writer's folder on request, refresh any derived scores and delete the private data after grading.

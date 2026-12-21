<!-- Ahmad Serhal and Melissa Karakouzian -->
# Model evaluation

Read the [comparison report](prepared/report.md) or inspect the [nine evaluations](prepared/comparison.csv). The prepared folder is the current result set. The older results folder records a different experiment and is excluded from the comparison.

From the project root, use the interpreter configured in the [project README](../README.md).

```powershell
$env:PYTHONPATH = "src;."
& $py -m model_evaluation.tune_knn
& $py -m model_evaluation.evaluate_models
& $py -m model_evaluation.compare_models
& $py -m model_evaluation.unseen_writer_test
```

Tuning fits KNN using the recorded training subset and selects its settings on validation data. Evaluation needs the original and six matched CNN checkpoints. Comparison rebuilds charts and error reports from the saved test predictions. These commands refresh the prepared outputs. The written report describes this specific run. Recheck its numbers after changing models or data.

Use the Volunteer screen to collect drawings. The final command reads only consented app samples in data/volunteers, and saves private results in data/volunteers/.evaluation.json. No images means no score. Keep that directory private. Review class coverage before drawing conclusions.

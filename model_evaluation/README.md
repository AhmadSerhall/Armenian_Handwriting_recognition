# Week 3 Evaluation Module

This directory is Ahmad's isolated Week 3 evaluation work. It does not retrain
or alter the existing models, dataset, checkpoints, configs, or training code.

## Regular test-set evaluation

From the repository root:

~~~powershell
python model_evaluation/evaluate_models.py
python model_evaluation/compare_models.py
python model_evaluation/error_analysis.py model_evaluation/results/metrics/cnn.json
python model_evaluation/error_analysis.py model_evaluation/results/metrics/knn.json
~~~

The evaluator recreates the existing deterministic seed-42 class-stratified
test partition. It writes JSON metrics and confusion matrices under this
directory only. The original data does not include writer IDs, so this is not
an unseen-writer evaluation.

## Melissa integration

When available, place Melissa's existing artifacts at:

~~~text
week3_augmentation/artifacts/
  cnn_augmented.pth
  training_history.json
  augmentation_config.json
  class_mapping.json
  model_metadata.json
~~~

The evaluator checks every required file, verifies class_mapping.json against
the original mapping, and checks model_metadata.json has the same number of
classes. It reports the model as pending when artifacts are missing, rather
than creating a placeholder result.

## Volunteer unseen-writer samples

Keep volunteer data out of data/ and place it beneath the owned directory:

~~~text
model_evaluation/unseen_samples/
  <exact original class folder name>/
    volunteer_001.png
    volunteer_002.png
~~~

For example, use the exact original folder name, such as Armenian-A. Folders
may cover only the characters a volunteer supplied, but every folder must match
the original class mapping. The script validates image formats and labels,
never trains on these images, and stores outputs separately:

~~~powershell
python model_evaluation/unseen_writer_test.py --samples-root model_evaluation/unseen_samples
~~~

Do not put names, identifiers, or other personal information in file names.

## Outputs

- results/metrics/: complete machine-readable records, including predictions.
- results/plots/: standard and normalized confusion matrices plus comparisons.
- results/reports/: Markdown comparison and error-analysis reports.
- comparison.csv and comparison.json: experimental-comparison tables.

All reported values come from saved model artifacts and actual images only.

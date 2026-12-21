<!-- Ahmad Serhal and Melissa Karakouzian -->
# How well does Aybloom recognize Armenian handwriting?

The baseline CNN recognized 4,064 of 5,040 test letters. The tuned nearest-neighbor classifier recognized 1,645. The difference was **48.00 percentage points**, comfortably above the 15-point target. The original augmented CNN fell behind the baseline. Milder augmentation produced mixed results across three seeds.

## Data and loading

The prepared Mashtots dataset contains 33,586 distinct images across 38 classes. ԵՎ is excluded, and ՈՒ is a single class. The class-stratified split contains 23,506 training, 5,040 validation and 5,040 test images. Each model used the same 6,080 selected training rows, 160 per letter. The split seed was 42. Writer identities are unavailable.

The directory loader opens images with Pillow, applies the shared grayscale preprocessor and returns a channel-first float32 tensor and an integer label. For these experiments we loaded the saved arrays in manifest order. The CNN uses batches of 64 shaped (B, 1, 64, 64), with values scaled from [0, 1] to [−1, 1]. Only training is shuffled. Validation selects the checkpoint, and evaluation runs with dropout and gradients disabled.

The evaluator verifies the saved split hashes and checks pixel hashes, source paths, row numbers and labels across every partition. It rejects repeated images and incompatible class IDs. The earlier 5,043-row evaluation reconstructed a different split. It included 854 byte-identical matches to the current training selection, so its figures are excluded here. The original checkpoint files predate the new evaluation manifest. Their original training history cannot be reconstructed from weights alone.

## Nearest neighbors

KNN provides a simple comparison with a network that learns its own features. Each 64 × 64 image becomes a row of 4,096 grayscale intensities in [0, 1]. The classifier stores the labeled rows and compares each query with the nearest training images.

We tried 1, 3, 5, 7 and 9 neighbors with both Euclidean and Manhattan distance and either equal or inverse-distance votes. The [20 validation trials](tuning.json) used the same 5,040 validation images. Computing nine neighbors once per metric allowed us to reuse their distances for smaller neighborhoods. Exact matches take precedence over nonzero distances. The selected scikit-learn model used nine Euclidean neighbors and distance weighting. Its validation accuracy was 33.73%. The previous five-neighbor baseline scored 32.54% on the test set. Tuning recovered five additional letters.

## Held-out results

| Model | Correct | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | Top three |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned KNN | 1,645 | 32.64% | 40.54% | 32.54% | 32.30% | 32.35% | 52.72% |
| CNN | 4,064 | 80.63% | 81.68% | 80.67% | 80.55% | 80.58% | 94.37% |
| Original augmented CNN | 3,470 | 68.85% | 72.74% | 68.93% | 68.77% | 68.78% | 87.94% |

Accuracy counts correct first choices. Precision measures how often a predicted letter is right. Recall measures how often the classifier finds a given letter. F1 is their harmonic mean. Macro averages give each letter equal weight. Weighted averages use class frequencies. Top-three accuracy counts a hit if the correct letter appears among the three highest scores, breaking ties by class ID. KNN can have many tied zero scores, so its top-three figure needs caution.

![Macro and weighted scores](plots/metric_comparison.png)

[Full numerical results](comparison.csv) · [Accuracy](plots/accuracy_comparison.png) · [Top three](plots/top3_accuracy_comparison.png) · [Per-letter recall](plots/per_character_accuracy_comparison.png)

## Where the classifiers struggled

KNN predicted Օ for 60 examples of Ծ and 42 examples of Շ. The CNN's most frequent error was Ջ read as Ձ, 50 times. The original augmented network read Խ as Ի 53 times. Small shifts can change many raw pixel distances, while convolutions can recognize a stroke at several positions. That offers a plausible explanation for the gap. The observed errors alone cannot establish the cause.

Rows in the matrices are true letters and columns are predictions. Normalized rows show fractions of each true class.

| Model | Counts | Row fractions | Errors | Examples |
|---|---|---|---|---|
| KNN | [Matrix](plots/knn_confusion_matrix.png) | [Normalized](plots/knn_normalized_confusion_matrix.png) | [Pairs](reports/knn_error_analysis.md) | [Images](reports/knn_representative_errors.png) |
| CNN | [Matrix](plots/cnn_confusion_matrix.png) | [Normalized](plots/cnn_normalized_confusion_matrix.png) | [Pairs](reports/cnn_error_analysis.md) | [Images](reports/cnn_representative_errors.png) |
| Augmented CNN | [Matrix](plots/cnn_augmented_confusion_matrix.png) | [Normalized](plots/cnn_augmented_normalized_confusion_matrix.png) | [Pairs](reports/cnn_augmented_error_analysis.md) | [Images](reports/cnn_augmented_representative_errors.png) |

## Augmentation and variability

The original five-epoch augmented run lost 11.79 points relative to the original baseline. The [accuracy curves](plots/training_accuracy_comparison.png) and [loss curves](plots/training_loss_comparison.png) show why retaining the best validation checkpoint mattered. The augmented run peaked at epoch 3, whereas the original baseline peaked at epoch 5.

For a separate experiment, we paired each baseline with a milder augmentation policy on identical training rows. Only training images were changed. Details are in the [augmentation notes](../../model_augmentation/README.md).

| Seed | Baseline | Mild augmentation | Change in points |
|---|---:|---:|---:|
| 42 | 81.31% | 74.42% | −6.88 |
| 123 | 80.02% | 74.21% | −5.81 |
| 2026 | 67.20% | 80.56% | +13.35 |
| Mean | 76.18% | 76.40% | +0.22 |

![Paired augmentation results](plots/augmentation.png)

The sample standard deviations were 7.80 points for the baseline, 3.60 for augmentation and 11.39 for the paired change. The five-point target was missed. Two pairs lost accuracy and one gained substantially. KNN uses fixed neighbors on the same data, so repeating it with just a different initialization seed would give no meaningful measure of variability.

## Application and independent writers

The Streamlit app uses the original validation-selected CNN. Recognition accepts drawings and uploads and shows three softmax scores. Practice gives feedback on a target letter and counts the first attempt of each round. Volunteer mode collects anonymous drawings only after consent and explicit label confirmation. It stores them separately from model training. The evaluation script checks for duplicates, validates the consent metadata and reports accuracy by writer as well as across all samples.

No real volunteer drawings were available. Independent-writer accuracy is therefore unknown. The Mashtots split cannot rule out writers appearing in multiple partitions. For the next experiment, freeze the models before collecting new handwriting, check the labels and coverage of each writer, and compare performance on scans and drawings. A larger training selection and a validation study of individual transformations would help explain the remaining errors.

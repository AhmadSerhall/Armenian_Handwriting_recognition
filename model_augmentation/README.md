<!-- Ahmad Serhal and Melissa Karakouzian -->
# Training with augmentation

The original experiment applied an affine transform and Gaussian noise to each training image. Its settings, history, class IDs and checkpoint are in `artifacts`. The metadata records the selected epoch and file hashes.

The matched experiment uses `MILD` in `scripts/cnn_experiments.py`. Each training image has a 55% chance of being transformed. The limits are 4 degrees of rotation, one pixel of translation along each axis, 3% scaling and 6% brightness change. A 3×3 blur is applied to 12% of transformed images. Gaussian noise has a standard deviation of 0.007 on the unit scale. There are no flips. The transform clips pixels to [0, 1] before the CNN conversion to [−1, 1].

Run `python -m scripts.cnn_experiments` from the project root with the interpreter and module path described in the [project instructions](../README.md). Validation and test loaders use fixed pixels. The augmentation generator is independent of the shuffle generator.

[The training preview](../reports/prepared_evaluation/training_pairs.png) shows one example per numeric label, with the source on the left and the sampled result on the right. Some pairs are unchanged by design. A preview is a spot check. It cannot prove that every possible transformation preserves every letter.

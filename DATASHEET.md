# ArmScribe AI dataset datasheet

## Source and labels

The verified source archive is `data/raw/mashtots-uppercase.zip`. The recognition task uses 38 uppercase classes. It excludes yev (`ԵՎ`), source folder `Train/36`, from preparation, dataset loading, training, and validation. The original archive and the earlier 39-class export are preserved. [Mashtots Kaggle mirror](https://www.kaggle.com/datasets/metroyizheton/mashtots)

## Inspection and cleaning

All 33,620 in-scope images decoded as 64 × 64 grayscale PNGs. No corrupt or constant images were found. The pipeline excluded 34 same-class exact duplicates and found zero exact duplicates with conflicting labels, leaving 33,586 images. Exact duplicate detection uses SHA-256 of the preprocessed image pixels. The class counts and contact sheet support spot checks.

## Preprocessing and splits

Preparation converts images to grayscale, resizes to 64 × 64 with Lanczos when necessary, and saves `float32` pixel values in `[0, 1]`. The PyTorch image loader applies its configured normalization when reading class folders.

| Split | Images | Classes |
|---|---:|---:|
| Train | 23,506 | 38 |
| Validation | 5,040 | 38 |
| Test | 5,040 | 38 |

The splits use seed 42 and stratify by class. The source provides no writer IDs, so these splits cannot establish generalization to unseen writers. A complete `source_path,writer_id` CSV enables writer-disjoint splitting with `--writers`.

## Reproduction

After installing the project dependencies and editable package, run from the project directory.

```powershell
python scripts/prepare_data.py
```

The default destination is `data/processed/mashtots_uppercase_38`. Use `--output` with a fresh directory for repeat runs. Each split has an NPZ containing `images` and `labels` and a CSV manifest. Use `class_counts.csv` for the contiguous project class IDs and `audit.json` for preparation statistics. The original Mashtots archive IDs remain in the manifest source paths.

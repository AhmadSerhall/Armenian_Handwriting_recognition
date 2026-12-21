<!-- Ahmad Serhal and Melissa Karakouzian -->
# Aybloom AI dataset datasheet

## Source and labels

The submission uses the Mashtots images under `data/compressed-dataset/`. The 38 labels include ՈՒ as a single class. ԵՎ is excluded. The [Mashtots mirror](https://www.kaggle.com/datasets/metroyizheton/mashtots) describes the source. Check redistribution terms with the source before public release. No separate redistribution permission is asserted here.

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

Run `python -m scripts.reproduce` from the project root after installing the requirements. On the first run this creates `data/processed/mashtots_uppercase_38/`. Each split has an NPZ file with images and labels and a CSV with source paths and pixel fingerprints. Use `class_counts.csv` for class IDs and `audit.json` for totals.

## Volunteer data

Participation is optional. Each writer may contribute up to three images per class. The app saves a normalized 64 × 64 PNG and embeds the label, consent version and time. Files are grouped by private writer code in `data/volunteers/`. A code identifies a collection and cannot prove that two collections belong to different people. Never include these files in the submission or in training. Honor removal requests and delete the collection after grading.

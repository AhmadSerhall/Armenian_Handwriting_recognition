# ArmScribe AI dataset datasheet

## Source and labels

The uppercase working copy was assembled from the public Mashtots Kaggle mirror on 9 December 2026. Its archive index contains 70,060 PNG files in 78 numeric class folders. The uppercase subset uses folders `Train/0` through `Train/38`. Of the 34,506 uppercase files, 33,620 came from the project's existing copy and matched the Kaggle index by filename, uncompressed size and CRC32. The remaining 886, all from `Train/36`, were downloaded from the same archive and verified when extracted. The uppercase form of yev is represented as `ԵՎ` in the project mapping. [Mashtots Kaggle mirror](https://www.kaggle.com/datasets/metroyizheton/mashtots) · [UN technical reference for uppercase yev](https://unstats.un.org/unsd/geoinfo/UNGEGN/docs/pubs/UNGEGN%20tech%20ref%20manual_m87_combined.pdf#page=67)

The verified archive is stored at `data/raw/mashtots-uppercase.zip`. Lowercase samples and volunteer data are outside this preparation run. Redistribution terms were not verified.

## Inspection and cleaning

All 34,506 uppercase images decoded successfully as 64 × 64 grayscale PNGs. No corrupt or constant images were found. Exact matching uses a SHA-256 digest of each normalized grayscale image. The preparation excluded 35 same-class duplicates and found zero exact matches with conflicting labels. The cleaned set contains 34,471 images, with 775 to 932 retained images per class. Folder labels and a sample contact sheet support spot checks. The audit does not establish the correctness of every handwritten label, quantify near-duplicates, or measure collection and device bias.

## Preprocessing and splits

The shared preprocessor converts to grayscale, resizes to 64 × 64 with Lanczos when necessary, and scales pixel values to `float32` in `[0, 1]`. All 39 classes passed checks for output dimensions, type, and finite values in range. The preparation preserves the input images and writes derived arrays and manifests under `data/processed/mashtots_uppercase`.

| Split | Images | Classes |
|---|---:|---:|
| Train | 24,125 | 39 |
| Validation | 5,173 | 39 |
| Test | 5,173 | 39 |

The archive provides class and numbered sample paths and has no writer metadata. The published split uses seed 42 and stratifies by class at approximately 70/15/15. It keeps exact image duplicates out of separate splits. Writers may appear in multiple splits, so scores from these partitions cannot establish generalization to unseen writers. A complete `source_path,writer_id` CSV enables writer-disjoint splitting through `--writers`.

## Reproduction

After installing the project dependencies and editable package, run from the project directory:

```powershell
python scripts/prepare_data.py
```

For another run, pass `--output` with a fresh destination. Each split has an NPZ containing `images` and `labels`, and a CSV whose `array_index` matches the NPZ order. `class_counts.csv` records all 39 IDs, image counts and exclusions by class. `excluded.csv` lists individual exclusions, `contact_sheet.png` displays three examples per class, and `audit.json` records the source, coverage and split settings.

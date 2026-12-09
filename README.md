# ArmScribe AI

ArmScribe recognizes 38 uppercase Armenian characters from grayscale handwriting images. The project excludes `ԵՎ`. The [dataset datasheet](DATASHEET.md) describes the source, the class mapping, and the prepared train, validation, and test partitions.

## Setup and dataset validation

From the repository root with Python and a virtual environment active:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest
python scripts/validate_dataset.py --strict-class-count
python scripts/visualize_dataset.py
```

Use `python scripts/prepare_data.py` to build the 38-class split from the local Mashtots archive. If the default export already exists, pass `--output` with a fresh directory. The dataset and experiment artifacts are local files.

## CNN and k-NN training

Run both models on the verified Mashtots partitions:

```powershell
python scripts/train_and_compare_models.py
python scripts/evaluate.py results/cnn_no_augmentation/metrics.json
python scripts/compare_models.py --cnn-metrics results/cnn_no_augmentation/metrics.json --knn-metrics results/knn/metrics.json
```

The experiment tunes CNN learning rate and batch size on validation subsets, using seed 42 and two epochs per trial. It trains the selected no-augmentation CNN for five epochs and saves the checkpoint with the highest validation accuracy. Both final models train on the same 160 images per class from the prepared training partition and use the complete prepared test partition. The runner saves the exact training indices, manifest digests, model files, curves, predictions, per-class metrics, and confusion matrices. Pass `--train-per-class 0` to use the entire prepared training partition. Use `--output results/new_experiment` for a repeat run so the saved results remain available.

The CNN uses three convolutional blocks with 32, 64, and 128 channels. Each block uses batch normalization, ReLU, and max pooling. Adaptive average pooling precedes the fully connected classifier. Training uses Adam and cross-entropy loss. The k-NN baseline uses five distance-weighted neighbors and flattened grayscale pixels.

The completed run is summarized in the [performance review](reports/model_comparison/performance_review.md).

## Volunteer handwriting collection plan

Mashtots supplies no writer IDs. Keep new volunteer samples in a separate writer-identified dataset so the team can measure performance on unseen writers.

1. Pilot the form with 3 willing adults and check that every glyph is legible and that the forms scan cleanly. Aim for 15–20 writers for the first collection, with three handwritten instances of each of the 38 classes per writer.
2. Give each volunteer the same blank form with printed prompts outside the writing boxes. Ask for one character per box in their usual handwriting. Scan or photograph the page straight on in even light, and crop each box without including the prompt.
3. Explain the project, who will have access to the images, and how volunteers can withdraw. Obtain agreement before collection and assign random writer codes such as `W017`. Store contact and consent records separately from image files. Use an upright page with no names or other writing in the image crops.
4. Store a private manifest with `source_path,writer_id,class_label,repetition`. Check the expected class and repetition counts for each writer, flag unreadable or mislabeled crops, and record any exclusions. Preserve the raw scan separately from the cropped images.
5. Use the volunteer dataset as a separate unseen-writer test set after model selection on Mashtots is complete. If volunteers are later used for training, assign each writer to exactly one partition and verify that the writer ID sets are disjoint. Keep the same writer together across pages and scanning sessions.

The plan is ready for a pilot. Collection and volunteer evaluation have yet to take place.

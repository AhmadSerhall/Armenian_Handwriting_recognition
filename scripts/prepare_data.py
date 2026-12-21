# Ahmad Serhal and Melissa Karakouzian
"""Audit Mashtots uppercase images and produce reproducible model inputs."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

from aybloom.data.preprocessing import ImagePreprocessor
from aybloom.data.splitting import WriterIndependentSplitter


LABELS = [chr(code) for code in range(0x531, 0x557)]
LABELS.insert(LABELS.index("Չ"), "ՈՒ")
# Mashtots uses the uppercase form of yev at numeric class 36.
LABELS.remove("Ւ")
ARCHIVE_LABELS = LABELS.copy()
ARCHIVE_LABELS.insert(36, "ԵՎ")
PARTITIONS = ("train", "validation", "test")
FRACTIONS = np.array([0.70, 0.15, 0.15])
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def directory_images(root):
    for folder in sorted(root.iterdir()):
        label = folder.name.split("-", 1)[0]
        if not folder.is_dir() or label not in LABELS:
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                yield label, path.relative_to(root).as_posix(), folder.name, path.read_bytes()


def archive_images(archive):
    for name in sorted(archive.namelist()):
        path = name.split("/")
        if len(path) != 3 or path[0] != "Train" or not path[1].isdecimal():
            continue
        class_id = int(path[1])
        if class_id >= len(ARCHIVE_LABELS) or Path(name).suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = ARCHIVE_LABELS[class_id]
        if label in LABELS:
            yield label, name, f"Train/{class_id}", archive.read(name)


def scan(samples, writers):
    preprocessor = ImagePreprocessor(normalize=False)
    counts = {label: Counter() for label in LABELS}
    formats = Counter()
    rejected = []
    hashes = defaultdict(list)
    folders = {}
    previews = {}
    for label, relative, folder, data in samples:
        if label in folders and folders[label] != folder:
            raise ValueError(f"Multiple folders for label {label}")
        folders[label] = folder
        counts[label]["candidates"] += 1
        try:
            with Image.open(BytesIO(data)) as image:
                image.verify()
            with Image.open(BytesIO(data)) as image:
                image.load()
                key = f"{image.format} {image.mode} {image.width}x{image.height}"
                pixels = preprocessor.preprocess(image).squeeze(0).numpy()
        except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as error:
            rejected.append((relative, label, "decode failure", str(error)))
            counts[label]["corrupt"] += 1
            continue
        formats[key] += 1
        if (pixels.shape != (64, 64) or pixels.dtype != np.float32
                or not np.isfinite(pixels).all() or pixels.min() < 0
                or pixels.max() > 1):
            raise ValueError(f"Unexpected preprocessing output for {relative}")
        counts[label]["preprocessing_passed"] += 1
        if pixels.min() == pixels.max():
            counts[label]["blank"] += 1
            rejected.append((relative, label, "constant pixels", ""))
            continue
        if len(previews.get(label, [])) < 3:
            previews.setdefault(label, []).append(pixels)
        digest = hashlib.sha256(pixels.tobytes()).hexdigest()
        row = (relative, label, writers.get(relative, ""), digest)
        hashes[digest].append((row, pixels if not hashes[digest] else None))

    rows = []
    images = []
    for group in hashes.values():
        labels = {row[1] for row, _ in group}
        for index, (row, pixels) in enumerate(group):
            if len(labels) > 1:
                reason = "conflicting duplicate"
            elif index:
                reason = "same-label duplicate"
            else:
                rows.append(row)
                images.append(pixels)
                counts[row[1]]["retained"] += 1
                continue
            counts[row[1]][reason] += 1
            rejected.append((row[0], row[1], reason, group[0][0][0]))
    return rows, images, counts, formats, rejected, folders, previews


def assign_splits(rows, seed, writer_metadata_supplied):
    rng = np.random.default_rng(seed)
    labels = sorted({row[1] for row in rows})
    if writer_metadata_supplied:
        from sklearn.model_selection import GroupShuffleSplit

        groups = np.array([row[2] for row in rows])
        if not all(group.strip() for group in groups):
            raise ValueError("Writer metadata must cover every retained sample.")
        targets = np.array([labels.index(row[1]) for row in rows])
        totals = np.bincount(targets)
        best = None
        for train, holdout in GroupShuffleSplit(
            n_splits=100, test_size=0.30, random_state=seed
        ).split(rows, groups=groups):
            if len(set(groups[holdout])) < 2:
                continue
            val, test = next(GroupShuffleSplit(
                n_splits=1, test_size=0.5, random_state=int(rng.integers(2**31))
            ).split(holdout, groups=groups[holdout]))
            partitions = dict(zip(PARTITIONS, (train, holdout[val], holdout[test])))
            distribution = np.array([
                np.bincount(targets[indices], minlength=len(labels))
                for indices in partitions.values()
            ])
            if (distribution == 0).any():
                continue
            error = np.abs(distribution / totals - FRACTIONS[:, None]).mean()
            if best is None or error < best[0]:
                best = error, partitions
        if best is None:
            raise ValueError("Could not find a writer-disjoint split covering every class.")
        partitions = best[1]
        WriterIndependentSplitter().validate_partition_writers({
            name: groups[indices] for name, indices in partitions.items()
        })
        return partitions

    partitions = {name: [] for name in PARTITIONS}
    by_label = defaultdict(list)
    for index, row in enumerate(rows):
        by_label[row[1]].append(index)
    for label, indices in sorted(by_label.items()):
        if len(indices) < 3:
            raise ValueError(f"Fewer than three usable samples for {label}")
        shuffled = rng.permutation(indices)
        validation = max(1, round(len(indices) * FRACTIONS[1]))
        test = max(1, round(len(indices) * FRACTIONS[2]))
        partitions["validation"].extend(shuffled[:validation])
        partitions["test"].extend(shuffled[validation:validation + test])
        partitions["train"].extend(shuffled[validation + test:])
    return {name: np.array(indices) for name, indices in partitions.items()}


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def prepare(root, output, seed, writer_csv):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    writers = {}
    if writer_csv is not None:
        with writer_csv.open(encoding="utf-8-sig", newline="") as file:
            for record in csv.DictReader(file):
                path = record["source_path"]
                if path in writers:
                    raise ValueError(f"Repeated writer metadata path: {path}")
                writers[path] = record["writer_id"].strip()
    if root.is_dir():
        scanned = scan(directory_images(root), writers)
    else:
        with ZipFile(root) as archive:
            scanned = scan(archive_images(archive), writers)
    rows, images, counts, formats, rejected, folders, previews = scanned
    if not rows:
        raise ValueError("The source contains no usable uppercase samples.")
    indices = assign_splits(rows, seed, writer_csv is not None)
    mapping = {label: index for index, label in enumerate(LABELS)}
    if sorted(index for split in indices.values() for index in split) != list(range(len(rows))):
        raise ValueError("Split assignments must cover each retained sample exactly once.")
    output.mkdir(parents=True, exist_ok=False)
    for name, split in indices.items():
        selected = [rows[index] for index in split]
        targets = np.array([mapping[row[1]] for row in selected], dtype=np.int64)
        np.savez_compressed(
            output / f"{name}.npz",
            images=np.stack([images[index] for index in split]),
            labels=targets,
        )
        write_csv(output / f"{name}.csv",
                  ("array_index", "source_path", "label", "class_id", "writer_id", "sha256"),
                  ((i, path, label, target, writer, digest)
                   for i, ((path, label, writer, digest), target)
                   in enumerate(zip(selected, targets))))
        for row in selected:
            counts[row[1]][name] += 1
    write_csv(output / "excluded.csv", ("source_path", "label", "reason", "detail"), rejected)
    fields = ("candidates", "preprocessing_passed", "corrupt", "blank",
              "same-label duplicate", "conflicting duplicate", "retained", *PARTITIONS)
    write_csv(output / "class_counts.csv", ("class_id", "label", "folder", *fields),
              ((i, label, folders.get(label, ""), *(counts[label][key] for key in fields))
               for label, i in mapping.items()))
    sheet = Image.new("L", (6 * 208, 7 * 94), 238)
    draw = ImageDraw.Draw(sheet)
    for label, class_id in mapping.items():
        x, y = (class_id % 6) * 208, (class_id // 6) * 94
        draw.text((x + 3, y + 3), f"ID {class_id:02d}  n={counts[label]['retained']}", fill=0)
        for i, pixels in enumerate(previews.get(label, [])):
            sheet.paste(Image.fromarray((pixels * 255).round().astype("uint8")),
                        (x + 3 + i * 67, y + 22))
    sheet.save(output / "contact_sheet.png")
    audit = {
        "source_root": str(root.resolve()),
        "seed": seed,
        "target_split_fractions": dict(zip(PARTITIONS, FRACTIONS.tolist())),
        "writer_independent": writer_csv is not None,
        "class_to_id": mapping,
        "classes_present": len(folders),
        "classes_preprocessing_verified": sum(bool(c["preprocessing_passed"]) for c in counts.values()),
        "classes_without_usable_samples": [label for label in LABELS if not counts[label]["retained"]],
        "source_image_formats": formats,
        "totals": {key: sum(c[key] for c in counts.values()) for key in fields},
        "split_class_counts": {name: len({rows[i][1] for i in split})
                               for name, split in indices.items()},
    }
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
                                      encoding="utf-8")
    print(json.dumps(audit["totals"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/mashtots-uppercase.zip"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/mashtots_uppercase_38"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--writers", type=Path, help="CSV with source_path and writer_id columns")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        prepared = Path(staging) / "dataset"
        prepare(args.source, prepared, args.seed, args.writers)
        prepared.rename(args.output)

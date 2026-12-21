# Ahmad Serhal and Melissa Karakouzian
"""Writer-aware dataset splitting contracts."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit


@dataclass(frozen=True, slots=True)
class SplitRecord:
    """Minimal metadata required for a writer-independent split."""

    sample_id: str
    writer_id: str


class WriterIndependentSplitter:
    """Validate partition rules for splits that avoid writer leakage."""

    REQUIRED_PARTITIONS = frozenset({"train", "validation", "test"})

    def __init__(
        self,
        train_proportion: float = 0.70,
        validation_proportion: float = 0.15,
        test_proportion: float = 0.15,
    ) -> None:
        proportions = (
            train_proportion,
            validation_proportion,
            test_proportion,
        )
        if any(value <= 0 for value in proportions):
            raise ValueError("Split proportions must be greater than zero.")
        if abs(sum(proportions) - 1.0) > 1e-9:
            raise ValueError("Split proportions must add up to 1.0.")
        self.train_proportion = train_proportion
        self.validation_proportion = validation_proportion
        self.test_proportion = test_proportion

    def validate_records(self, records: Sequence[SplitRecord]) -> None:
        """Ensure a planned writer-aware split has usable metadata."""
        if not records:
            raise ValueError("At least one record is required for splitting.")
        if any(not record.writer_id.strip() for record in records):
            raise ValueError("Every split record must include a writer_id.")

    def validate_partition_writers(
        self,
        partition_writers: Mapping[str, Iterable[str]],
    ) -> None:
        """Raise when an expected partition is missing or writers overlap."""
        received_partitions = set(partition_writers)
        if received_partitions != self.REQUIRED_PARTITIONS:
            raise ValueError(
                "Partitions must be exactly: train, validation, and test."
            )

        normalized = {
            name: set(writer_ids) for name, writer_ids in partition_writers.items()
        }
        all_writers: set[str] = set()
        for name in sorted(self.REQUIRED_PARTITIONS):
            writers = normalized[name]
            if not writers:
                raise ValueError(f"The {name} partition must include a writer.")
            overlap = all_writers.intersection(writers)
            if overlap:
                joined_writers = ", ".join(sorted(overlap))
                raise ValueError(
                    f"Writer leakage detected across partitions: {joined_writers}."
                )
            all_writers.update(writers)

    def split(self, records: Sequence[SplitRecord]) -> dict[str, list[SplitRecord]]:
        """Allocate whole writers, balancing sample counts toward the requested fractions."""
        self.validate_records(records)
        if len({r.sample_id for r in records}) != len(records):
            raise ValueError("Duplicate sample IDs.")
        groups = {}
        for record in records:
            groups.setdefault(record.writer_id.strip(), []).append(record)
        if len(groups) < 3:
            raise ValueError("Three distinct writers are required.")
        targets = {"train": self.train_proportion, "validation": self.validation_proportion,
                   "test": self.test_proportion}
        partitions = {name: [] for name in targets}
        ordered = sorted(groups, key=lambda w: (-len(groups[w]), w))
        for i, writer in enumerate(ordered):
            empty = [p for p, rows in partitions.items() if not rows]
            choices = empty if len(ordered) - i == len(empty) else list(targets)
            chosen = max(choices, key=lambda p: targets[p] * len(records) - len(partitions[p]))
            partitions[chosen].extend(groups[writer])
        self.validate_partition_writers({p: {r.writer_id.strip() for r in rows}
                                         for p, rows in partitions.items()})
        return partitions


@dataclass(frozen=True, slots=True)
class StratifiedSplitIndices:
    """Class-balanced train, validation, and test index partitions."""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray


def create_stratified_split_indices(
    labels: Sequence[int],
    *,
    train_proportion: float = 0.70,
    validation_proportion: float = 0.15,
    test_proportion: float = 0.15,
    random_state: int = 42,
) -> StratifiedSplitIndices:
    """Split labelled samples while preserving class balance.

    This is not writer-independent: use it only when source writer identifiers
    are unavailable, as is currently the case for the compressed dataset.
    """
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("labels must be a non-empty one-dimensional sequence.")
    proportions = train_proportion, validation_proportion, test_proportion
    if any(value <= 0 for value in proportions):
        raise ValueError("Split proportions must be greater than zero.")
    if abs(sum(proportions) - 1.0) > 1e-9:
        raise ValueError("Split proportions must add up to 1.0.")
    temporary_proportion = validation_proportion + test_proportion
    class_counts = np.unique(values, return_counts=True)[1]
    minimum_per_class = int(np.ceil(2 / temporary_proportion))
    if class_counts.min() < minimum_per_class:
        raise ValueError(
            "Each class needs at least "
            f"{minimum_per_class} samples for this three-way stratified split."
        )

    all_indices = np.arange(len(values))
    first_split = StratifiedShuffleSplit(
        n_splits=1,
        test_size=temporary_proportion,
        random_state=random_state,
    )
    train_indices, temporary_indices = next(first_split.split(all_indices, values))
    temporary_labels = values[temporary_indices]
    validation_fraction_of_temporary = validation_proportion / temporary_proportion
    second_split = StratifiedShuffleSplit(
        n_splits=1,
        test_size=1.0 - validation_fraction_of_temporary,
        random_state=random_state,
    )
    validation_relative, test_relative = next(
        second_split.split(temporary_indices, temporary_labels)
    )
    return StratifiedSplitIndices(
        train=np.sort(train_indices),
        validation=np.sort(temporary_indices[validation_relative]),
        test=np.sort(temporary_indices[test_relative]),
    )

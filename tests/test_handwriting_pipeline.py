# Ahmad Serhal and Melissa Karakouzian
import numpy as np
from PIL import Image
import pytest

from aybloom.inference.predictor import CharacterPredictor, prepare_drawing
from scripts.prepare_data import LABELS, assign_splits
from scripts.score_drawings import samples

MAPPING = dict(zip(LABELS, range(38)))


def test_prepared_image_and_mapping_order():
    pixels = np.zeros((64, 64), np.uint8)
    pixels[9:40, 30:33] = 185
    assert np.array_equal(np.asarray(prepare_drawing(Image.fromarray(pixels))), pixels)
    wrong = dict(MAPPING)
    wrong[LABELS[0]], wrong[LABELS[1]] = 1, 0
    with pytest.raises(ValueError, match="Class order"):
        CharacterPredictor(None, wrong)


def test_writer_partitions_are_disjoint():
    rows = [(f"{writer}/{i}.png", label, str(writer), "")
            for writer in range(10) for i, label in enumerate(LABELS)]
    groups = assign_splits(rows, 42, True)
    assert sorted(np.concatenate(list(groups.values()))) == list(range(len(rows)))
    writers = set()
    for indices in groups.values():
        assert {rows[i][1] for i in indices} == set(LABELS)
        current = {rows[i][2] for i in indices}
        assert not current.intersection(writers)
        writers.update(current)
    with pytest.raises(ValueError, match="metadata"):
        assign_splits([("a", LABELS[0], "", "")], 42, True)


def test_volunteer_structure(tmp_path):
    with pytest.raises(ValueError, match="No volunteer"):
        list(samples(tmp_path, MAPPING))
    folder = tmp_path / "W001" / "24"
    folder.mkdir(parents=True)
    path = folder / "a.png"
    Image.new("L", (12, 12)).save(path)
    assert list(samples(tmp_path, MAPPING)) == [(path, "W001", 24)]
    Image.new("L", (12, 12)).save(tmp_path / "bad.png")
    with pytest.raises(ValueError, match="Expected"):
        list(samples(tmp_path, MAPPING))

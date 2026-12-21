# Ahmad Serhal and Melissa Karakouzian
import numpy as np
from PIL import Image, ImageDraw
import pytest
from aybloom.data.splitting import SplitRecord, WriterIndependentSplitter
from demo.collection import new_writer, save_sample, progress
from model_evaluation.core import canonical, build_evaluation_record, check_selection
from model_evaluation.tune_knn import vote
from model_evaluation.unseen_writer_test import read_drawing
from scripts.prepare_data import LABELS


def drawing():
    image = Image.new("L", (180, 180), "white")
    ImageDraw.Draw(image).line([(20, 60), (90, 130), (130, 32)], fill=0, width=5)
    return image


def test_collection(tmp_path):
    writer = new_writer()
    for agree, confirmed in [(False, True), (True, False)]:
        with pytest.raises(ValueError):
            save_sample(tmp_path, writer, 12, drawing(), agree, confirmed)
    assert not list(tmp_path.iterdir())
    path = save_sample(tmp_path, writer, 12, drawing(), True, True)
    assert read_drawing(path, 12).shape == (64, 64)
    assert progress(tmp_path, writer)[12] == 1
    with pytest.raises(ValueError):
        read_drawing(path, 13)
    with pytest.raises(ValueError):
        save_sample(tmp_path, new_writer(), 12, drawing(), True, True)
    with pytest.raises(ValueError):
        save_sample(tmp_path, "../bad", 12, drawing(), True, True)


def test_grouping():
    rows = [SplitRecord(str(i), str(i // 4)) for i in range(40)]
    partitions = WriterIndependentSplitter().split(rows)
    assert [len(v) for v in partitions.values()] == [28, 8, 4]
    assert sum(len({r.writer_id for r in v}) for v in partitions.values()) == 10
    with pytest.raises(ValueError):
        WriterIndependentSplitter().split(rows[:8])


def test_labels_and_partitions():
    assert canonical({c+"-suffix": i for i,c in enumerate(LABELS)}) == dict(zip(LABELS,range(38)))
    with pytest.raises(ValueError):
        check_selection({"manifest_sha256": {"test": "old"}}, {"manifest_sha256": {"test": "new"}})


def test_distance_voting_and_top_three():
    d = np.array([[0., 0., 0.1], [0.1, 1., 1.]])
    labels = np.array([[3, 2, 3], [3, 2, 2]])
    assert vote(d, labels, "distance").tolist() == [2, 3]
    assert vote(d, labels, "uniform").tolist() == [3, 2]
    result = build_evaluation_record("fixture", np.arange(38), np.eye(38), LABELS)
    assert result["accuracy"] == result["top3_accuracy"] == result["f1_macro"] == 1

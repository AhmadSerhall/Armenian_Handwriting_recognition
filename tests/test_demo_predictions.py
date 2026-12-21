# Ahmad Serhal and Melissa Karakouzian
"""Focused tests for the recognition studio's model adapters."""

import numpy as np
import pytest
import torch
from io import BytesIO
from types import SimpleNamespace
from PIL import Image, ImageDraw
from sklearn.neighbors import KNeighborsClassifier

from aybloom.inference.predictor import CharacterPredictor
from aybloom.models import ArmenianCNN
from demo.components.model_predictions import load_predictor, predict_prepared
from scripts.prepare_data import LABELS

MAPPING = dict(zip(LABELS, range(38)))


def test_cnn_prediction_and_grad_cam():
    torch.manual_seed(42)
    model = ArmenianCNN(num_classes=38)
    predictor = CharacterPredictor(model, MAPPING, "cpu")
    image = Image.new("L", (64, 64))
    ImageDraw.Draw(image).line((18, 12, 44, 48), fill=255, width=4)
    result = predict_prepared("Standard CNN", predictor, image, MAPPING)
    assert len(result["top_three"]) == 3
    assert result["letter"] == result["top_three"][0][0]
    assert result["grad_cam"].size == (256, 256)
    assert result["grad_cam"].mode == "RGB"
    assert all(parameter.grad is None for parameter in model.parameters())


def test_knn_probability_columns_and_preprocessing():
    features = np.stack([np.full(4096, i / 37, dtype=np.float32) for i in range(38)])
    estimator = KNeighborsClassifier(n_neighbors=3, weights="distance").fit(
        np.repeat(features, 3, axis=0), np.repeat(np.arange(38), 3)
    )
    result = predict_prepared("k-NN", estimator, Image.new("L", (64, 64), 255), MAPPING)
    assert result["letter"] == LABELS[-1]
    assert result["confidence"] == 1
    assert len(result["top_three"]) == 3
    assert "grad_cam" not in result


def test_missing_checkpoint_reports_path(monkeypatch, tmp_path):
    from demo.components import model_predictions
    monkeypatch.setattr(model_predictions, "ROOT", tmp_path)
    monkeypatch.setitem(model_predictions.MODEL_PATHS, "Augmented CNN", tmp_path / "missing.pth")
    with pytest.raises(FileNotFoundError, match="missing.pth"):
        load_predictor("Augmented CNN", MAPPING)


def test_comparison_reuses_input_and_records_history_once(monkeypatch, tmp_path):
    from demo import app

    class Session(SimpleNamespace):
        def get(self, name, default=None):
            return getattr(self, name, default)

    state = Session(prediction_history=[])
    monkeypatch.setattr(app.st, "session_state", state)
    monkeypatch.setattr(app, "ROOT", tmp_path)
    model_paths = {name: tmp_path / name for name in app.MODEL_NAMES}
    for name in ("Standard CNN", "HOG + k-NN"):
        model_paths[name].touch()
    monkeypatch.setattr(app, "MODEL_PATHS", model_paths)
    monkeypatch.setattr(app, "load_model", lambda name, signature: name)
    prepared = Image.new("L", (64, 64))
    monkeypatch.setattr(app, "prepare_input", lambda source: prepared)
    calls = []

    def predict(name, predictor, canvas, mapping):
        assert canvas is prepared
        calls.append(name)
        return {"letter": LABELS[0], "confidence": 0.5,
                "top_three": [(LABELS[0], 0.5)], "preview": canvas}

    monkeypatch.setattr(app, "predict_prepared", predict)
    source = BytesIO(b"sample")
    results = app.run_predictions(source, "test", app.MODEL_NAMES, MAPPING)
    assert "Missing model" in results["Augmented CNN"]["error"]
    app.run_predictions(source, "test", app.MODEL_NAMES, MAPPING)
    assert calls == ["Standard CNN", "HOG + k-NN"]
    assert len(state.prediction_history) == 2


def test_practice_names_distinguish_similar_letters():
    from demo.app import letter_name

    assert letter_name("Վ") != letter_name("Կ")
    assert len({letter_name(letter) for letter in MAPPING}) == 38


def test_incomplete_demo_weights_are_skipped(tmp_path, monkeypatch):
    from demo.components import model_predictions as models

    monkeypatch.setattr(models, "LOCAL", tmp_path / "cnn_augmented.pth")
    monkeypatch.setattr(models, "FULL", tmp_path / "full/cnn_augmented.pth")
    models.LOCAL.touch()
    assert models.augmented_path() == models.ORIGINAL
    models.LOCAL.with_name("model_metadata.json").touch()
    assert models.augmented_path() == models.LOCAL


def test_pen_normalization_preserves_prepared_and_thin_images():
    from demo.components.model_predictions import prepare_input
    from aybloom.inference.predictor import prepare_drawing

    for size, width, should_thin in [(64, 6, False), (300, 4, False), (300, 28, True)]:
        image = Image.new("L", (size, size), 255)
        ImageDraw.Draw(image).line((size//2, 8, size//2, size-8), fill=0, width=width)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        actual = np.asarray(prepare_input(buffer))
        original = np.asarray(prepare_drawing(image))
        if should_thin:
            assert 0 < actual.sum() < original.sum()
        else:
            np.testing.assert_array_equal(actual, original)

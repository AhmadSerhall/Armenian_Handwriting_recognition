# Ahmad Serhal and Melissa Karakouzian
"""Inference adapters for the recognition studio and its model comparison."""

import json
from hashlib import sha256
from pathlib import Path

from demo.hog import hog
import joblib
import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.nn import functional as F

from aybloom.inference.predictor import CharacterPredictor, prepare_drawing

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "submission/models"
ORIGINAL = ROOT / "model_augmentation/artifacts/cnn_augmented.pth"
LOCAL = BUNDLE / "cnn_augmented.pth"
FULL = ORIGINAL.parent / "demo_full/cnn_augmented.pth"


def augmented_path():
    """Use a complete local bundle when available, preserving published files."""
    for path in (LOCAL, FULL):
        if path.is_file() and path.with_name("model_metadata.json").is_file():
            return path
    return ORIGINAL


HOG = "HOG + k-NN"
MODEL_PATHS = {
    "Standard CNN": BUNDLE / "best_model.pt",
    "Augmented CNN": augmented_path(),
    HOG: ROOT / "results/hog/knn.joblib",
}
MODEL_NAMES = tuple(MODEL_PATHS)
COMPARE_ALL = "Compare all three"


def load_predictor(name, mapping):
    """Load a local artifact, validating its label and preprocessing contract."""
    path = MODEL_PATHS[name]
    if not path.is_file():
        raise FileNotFoundError(f"Missing model: {path.relative_to(ROOT)}")
    if name in ("k-NN", HOG):
        estimator = joblib.load(path)
        if (estimator.n_features_in_ != (1764 if name == HOG else 4096)
                or not np.array_equal(estimator.classes_, np.arange(len(mapping)))):
            raise ValueError("k-NN artifact has incompatible features or class IDs.")
        if not hasattr(estimator, "predict_proba"):
            raise ValueError("k-NN artifact does not support probability predictions.")
        return estimator
    if name == "Augmented CNN":
        artifacts = path.parent
        mapping_path = artifacts / "class_mapping.json"
        metadata_path = artifacts / "model_metadata.json"
        for file in (mapping_path, metadata_path):
            if not file.is_file():
                raise FileNotFoundError(f"Missing artifact: {file.relative_to(ROOT)}")
        if json.loads(mapping_path.read_text(encoding="utf-8")) != mapping:
            raise ValueError("Augmented CNN class mapping differs from the current dataset.")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata.get("architecture") not in ("aybloom.models.ArmenianCNN", "armscribe.models.ArmenianCNN")
                or metadata.get("num_classes") != len(mapping)
                or metadata.get("preprocessing", {}).get("image_shape") != [1, 64, 64]
                or metadata.get("preprocessing", {}).get("model_range") != [-1, 1]):
            raise ValueError("Augmented CNN architecture or preprocessing is incompatible.")
        if metadata.get("checkpoint", {}).get("sha256") != sha256(path.read_bytes()).hexdigest():
            raise ValueError("Augmented CNN checkpoint does not match its metadata.")
    return CharacterPredictor.from_checkpoint(path, mapping)


def grad_cam(predictor, canvas, class_index):
    """Compute Grad-CAM for the last convolutional block using PyTorch autograd."""
    model = predictor.model
    with torch.enable_grad():
        batch = predictor.preprocess.preprocess(canvas).unsqueeze(0).to(predictor.device)
        # The final convolutional block precedes max pooling and adaptive pooling.
        features = model.features[:5](batch)
        logits = model.classifier(model.features[5:](features))
        gradients, = torch.autograd.grad(logits[0, class_index], features)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        heat = (features * weights).sum(dim=1, keepdim=True).relu()
        heat = F.interpolate(heat, size=(64, 64), mode="bilinear", align_corners=False)
        heat = heat.detach().cpu().numpy()[0, 0]
    maximum = float(heat.max())
    if not np.isfinite(heat).all() or maximum <= 0:
        raise ValueError("The predicted class has no positive Grad-CAM activation.")
    heat /= maximum
    # A warm overlay on the actual CNN input. Bright regions contribute most.
    base = np.asarray(canvas.convert("RGB"), dtype=np.float32)
    colors = np.stack((255 * heat, 115 * heat, 25 * heat), axis=-1)
    overlay = base * (1 - 0.65 * heat[..., None]) + colors * 0.65 * heat[..., None]
    return Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).resize(
        (256, 256), Image.Resampling.BILINEAR
    )


def predict_prepared(name, predictor, canvas, mapping):
    """Score a shared 64×64 image using each model's training preprocessing."""
    letters = sorted(mapping, key=mapping.get)
    if name in ("k-NN", HOG):
        features = np.asarray(canvas, dtype=np.float32).reshape(1, -1) / 255
        if name == HOG:
            features = hog(features)
        probabilities = predictor.predict_proba(features)[0]
        predicted = int(predictor.predict(features)[0])
        class_ids = predictor.classes_
        if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
                or not np.isclose(probabilities.sum(), 1)):
            raise ValueError("k-NN returned invalid probabilities.")
        order = np.argsort(-probabilities, kind="stable")[:3]
        choices = [(letters[int(class_ids[i])], float(probabilities[i])) for i in order]
        result = {
            "letter": letters[predicted],
            "confidence": float(probabilities[np.flatnonzero(class_ids == predicted)[0]]),
            "top_three": choices,
            "preview": canvas,
        }
        distances, rows = predictor.kneighbors(features)
        result["neighbors"] = list(zip(rows[0], distances[0]))
    else:
        with torch.inference_mode():
            batch = predictor.preprocess.preprocess(canvas).unsqueeze(0).to(predictor.device)
            logits = predictor.model(batch)
            if logits.shape != (1, len(mapping)) or not torch.isfinite(logits).all():
                raise ValueError("CNN returned invalid class scores.")
            values, indices = logits.softmax(dim=1)[0].topk(3)
            choices = [(letters[i], float(value)) for i, value in zip(indices.tolist(), values.tolist())]
        result = {"letter": choices[0][0], "confidence": choices[0][1],
                  "top_three": choices, "preview": canvas}
        try:
            result["grad_cam"] = grad_cam(predictor, canvas, mapping[result["letter"]])
        except (RuntimeError, ValueError, AttributeError, ImportError) as error:
            result["grad_cam_error"] = str(error)
    return result


def prepare_input(source):
    """Prepare a drawing or upload exactly once for all selected models."""
    with Image.open(source) as image:
        canvas = prepare_drawing(image)
        if image.size == (64, 64):
            return canvas
        # Reduce wide pen strokes by one pixel per edge. Skip fragile marks.
        thinner = canvas.filter(ImageFilter.MinFilter(3))
        ink = np.count_nonzero(np.asarray(canvas) > 127)
        remaining = np.count_nonzero(np.asarray(thinner) > 127)
        return thinner if ink and remaining >= 0.22 * ink else canvas

# Ahmad Serhal and Melissa Karakouzian
"""Shared batch inference for personal and aggregate evaluation."""

import numpy as np


def live_rankings(model, name, images):
    """Return class IDs ranked by descending score for each prepared image."""
    import torch
    from demo.hog import hog
    from demo.components.model_predictions import HOG

    if name.endswith("k-NN"):
        x = images.reshape(len(images), -1)
        if name == HOG:
            x = np.vstack([hog(x[i:i+128]) for i in range(0, len(x), 128)])
        predictions = model.predict_proba(x)
    else:
        with torch.inference_mode():
            x = torch.as_tensor(images).reshape(-1, 1, 64, 64)
            predictions = torch.cat([model.model(b.to(model.device)*2-1).cpu()
                                     for b in x.split(64)]).numpy()
    return np.argsort(-predictions, axis=1, kind="stable")

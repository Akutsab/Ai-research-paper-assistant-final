"""Multi-label arXiv category classifier (TensorFlow/Keras)."""
import json
import logging
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

logger = logging.getLogger(__name__)


def _major_minor(v: str) -> str:
    return ".".join(v.split(".")[:2])


class PaperClassifier:
    """Loads `classifier_full.keras` (raw text in -> label probabilities out) and `vocab.pkl`."""

    def __init__(self, artifacts_dir):
        artifacts_dir = Path(artifacts_dir)
        self._warn_on_version_mismatch(artifacts_dir)
        self.model = keras.models.load_model(artifacts_dir / "classifier_full.keras")
        with open(artifacts_dir / "vocab.pkl", "rb") as f:
            self.vocab = pickle.load(f)

    @staticmethod
    def _warn_on_version_mismatch(artifacts_dir: Path):
        path = artifacts_dir / "versions.json"
        if not path.exists():
            return
        saved = json.loads(path.read_text())
        for pkg, current in (("tensorflow", tf.__version__), ("keras", keras.__version__)):
            if pkg in saved and _major_minor(saved[pkg]) != _major_minor(current):
                logger.warning(
                    "Model was trained with %s %s but %s is installed here. If loading fails, "
                    "install the training version.", pkg, saved[pkg], current)

    def predict(self, text: str, threshold: float = 0.5, top_k: int = 5) -> dict:
        probs = self.model(tf.constant([text]), training=False).numpy()[0]
        order = np.argsort(-probs)
        ranked = [(self.vocab[i], float(probs[i])) for i in order if self.vocab[i] != "[UNK]"]
        labels = [l for l, p in ranked if p >= threshold] or [ranked[0][0]]  # always return something
        return {
            "labels": labels,
            "top_predictions": [{"label": l, "probability": round(p, 4)} for l, p in ranked[:top_k]],
        }

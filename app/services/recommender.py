"""Semantic paper recommender: SentenceTransformers + cosine similarity over paper titles."""
import json
import pickle
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util

from app.config import DEFAULT_REC_MODEL


class PaperRecommender:
    """Loads `embeddings.pkl`, `titles.pkl` and `meta.json` produced by training/build_recommender.py."""

    def __init__(self, artifacts_dir, model=None):
        artifacts_dir = Path(artifacts_dir)
        meta_path = artifacts_dir / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.model_name = meta.get("rec_model", DEFAULT_REC_MODEL)
        self.model = model or SentenceTransformer(self.model_name)  # `model` lets tests inject a stub
        with open(artifacts_dir / "embeddings.pkl", "rb") as f:
            self.embeddings = np.asarray(pickle.load(f), dtype="float32")
        with open(artifacts_dir / "titles.pkl", "rb") as f:
            self.titles = pickle.load(f)

    def recommend(self, query: str, k: int = 5) -> list:
        scores = util.cos_sim(self.embeddings, self.model.encode(query))[:, 0]
        top = torch.topk(scores, k=min(k, len(self.titles)), sorted=True)
        return [
            {"title": self.titles[i], "score": round(float(s), 4)}
            for s, i in zip(top.values.tolist(), top.indices.tolist())
        ]

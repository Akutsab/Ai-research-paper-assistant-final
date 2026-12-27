"""End-to-end smoke test: train on a tiny synthetic CSV, save, reload with the API's classifier class."""
import json
import sys

import pytest

pytest.importorskip("tensorflow")
pd = pytest.importorskip("pandas")
pytest.importorskip("sklearn")

THEMES = {
    "['cs.CV']": "image pixel convolution segmentation vision detection camera",
    "['cs.CL', 'cs.LG']": "language sentence translation token grammar corpus parsing",
    "['stat.ML']": "bayesian posterior sampling regression variance estimator kernel",
}


def make_csv(path, per_class=60):
    rows = []
    for terms, words in THEMES.items():
        w = words.split()
        for i in range(per_class):
            rows.append({"titles": f"{terms} paper {i}", "terms": terms,
                         "abstracts": " ".join(w[(i + j) % len(w)] for j in range(12)) + f" sample {i}"})
    pd.DataFrame(rows).to_csv(path, index=False)


def test_train_save_load_predict(tmp_path, monkeypatch):
    from training import train_classifier
    from app.services.classifier import PaperClassifier

    csv, out = tmp_path / "arxiv.csv", tmp_path / "artifacts"
    make_csv(csv)
    monkeypatch.setattr(sys, "argv", ["train", "--csv", str(csv), "--out", str(out),
                                      "--epochs", "6", "--batch-size", "16"])
    train_classifier.main()

    for name in ["classifier_full.keras", "vocab.pkl", "metrics.json", "versions.json",
                 "text_vectorizer_config.pkl"]:
        assert (out / name).exists(), name
    assert json.loads((out / "metrics.json").read_text())["test_micro_f1"] > 0.5

    clf = PaperClassifier(out)
    pred = clf.predict("image pixel convolution segmentation vision detection camera image pixel")
    assert pred["labels"] and "[UNK]" not in pred["labels"]
    assert pred["top_predictions"][0]["probability"] >= pred["top_predictions"][-1]["probability"]

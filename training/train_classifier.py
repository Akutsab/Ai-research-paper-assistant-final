"""Train the multi-label arXiv category classifier.

Run this in Colab (GPU) or anywhere else:
    python -m training.train_classifier --csv data/arxiv_data_210930-054931.csv --out artifacts

Outputs in --out:
    classifier_full.keras           raw text -> label probabilities (used by the API)
    vocab.pkl                       label vocabulary
    text_vectorizer_config.pkl      } Pickle copies of the TF-IDF vectorizer
    text_vectorizer_weights.pkl     } (config + weights), as in the original notebook
    metrics.json, training_curves.png, versions.json
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping

from training.data_utils import load_arxiv, prepare_labels, split_dataset, write_versions

AUTO = tf.data.AUTOTUNE


def make_dataset(df, lookup, batch_size, is_train):
    labels = tf.ragged.constant(df["terms"].values)
    label_binarized = lookup(labels).numpy()  # multi-hot
    ds = tf.data.Dataset.from_tensor_slices((df["abstracts"].values, label_binarized))
    if is_train:
        ds = ds.shuffle(batch_size * 10)
    return ds.batch(batch_size)


def plot_history(history, out_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, item in zip(axes, ["loss", "binary_accuracy"]):
        ax.plot(history.history[item], label=item)
        ax.plot(history.history["val_" + item], label="val_" + item)
        ax.set_xlabel("Epochs")
        ax.set_title(f"Train and validation {item}")
        ax.legend()
        ax.grid()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="arXiv CSV with titles, terms, abstracts")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--test-split", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-rows", type=int, default=None, help="use only N rows (quick smoke test)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("GPUs visible:", tf.config.list_physical_devices("GPU"))

    # ---------------- data
    df = load_arxiv(args.csv, args.max_rows)
    df_filtered = prepare_labels(df)
    train_df, val_df, test_df = split_dataset(df_filtered, args.test_split, args.seed)
    print(f"rows: train={len(train_df)} val={len(val_df)} test={len(test_df)}")

    # ---------------- labels -> multi-hot
    terms = tf.ragged.constant(train_df["terms"].values)
    lookup = layers.StringLookup(output_mode="multi_hot")
    lookup.adapt(terms)
    vocab = lookup.get_vocabulary()
    print("number of labels:", len(vocab))

    train_ds = make_dataset(train_df, lookup, args.batch_size, True)
    val_ds = make_dataset(val_df, lookup, args.batch_size, False)
    test_ds = make_dataset(test_df, lookup, args.batch_size, False)

    # ---------------- text vectorization (bigrams + TF-IDF)
    vocabulary = set()
    train_df["abstracts"].str.lower().str.split().apply(vocabulary.update)
    text_vectorizer = layers.TextVectorization(max_tokens=len(vocabulary), ngrams=2, output_mode="tf_idf")
    text_vectorizer.adapt(train_ds.map(lambda text, label: text))

    def vectorize(text, label):
        return text_vectorizer(text), label

    train_ds = train_ds.map(vectorize, num_parallel_calls=AUTO).prefetch(AUTO)
    val_ds = val_ds.map(vectorize, num_parallel_calls=AUTO).prefetch(AUTO)
    test_ds = test_ds.map(vectorize, num_parallel_calls=AUTO).prefetch(AUTO)

    # ---------------- model: shallow MLP with dropout
    model = keras.Sequential([
        layers.Dense(512, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(lookup.vocabulary_size(), activation="sigmoid"),  # one sigmoid per label
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["binary_accuracy"])
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                        callbacks=[EarlyStopping(patience=5, restore_best_weights=True)])
    plot_history(history, out / "training_curves.png")

    # ---------------- evaluation
    _, test_acc = model.evaluate(test_ds, verbose=0)
    _, val_acc = model.evaluate(val_ds, verbose=0)
    y_true, y_prob = [], []
    for x, y in test_ds:
        y_true.append(y.numpy())
        y_prob.append(model.predict(x, verbose=0))
    y_true = np.vstack(y_true)
    y_pred = (np.vstack(y_prob) >= 0.5).astype(int)
    metrics = {
        "test_binary_accuracy": round(float(test_acc), 4),
        "val_binary_accuracy": round(float(val_acc), 4),
        "test_micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "test_samples_f1": round(float(f1_score(y_true, y_pred, average="samples", zero_division=0)), 4),
        "test_exact_match": round(float(np.all(y_true == y_pred, axis=1).mean()), 4),
        "train_rows": len(train_df), "val_rows": len(val_df), "test_rows": len(test_df),
        "num_labels": len(vocab),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # ---------------- save: one end-to-end model (+ Pickle copies of vocab and vectorizer)
    classifier = keras.Sequential(
        [keras.Input(shape=(), dtype="string"), text_vectorizer, model], name="classifier_full")
    classifier.save(out / "classifier_full.keras")

    with open(out / "vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)
    with open(out / "text_vectorizer_config.pkl", "wb") as f:
        pickle.dump(text_vectorizer.get_config(), f)
    try:
        with open(out / "text_vectorizer_weights.pkl", "wb") as f:
            pickle.dump(text_vectorizer.get_weights(), f)
    except Exception as e:  # not needed by the API
        print("Could not pickle vectorizer weights:", e)

    # ---------------- verify the saved file reproduces the in-memory model
    reloaded = keras.models.load_model(out / "classifier_full.keras")
    sample = tf.constant(test_df["abstracts"].values[:8])
    diff = float(np.abs(classifier(sample, training=False).numpy()
                        - reloaded(sample, training=False).numpy()).max())
    print("reload check, max abs difference:", diff)
    assert diff < 1e-4, "Reloaded model differs from the trained one!"

    print("versions:", write_versions(out))
    print("Saved to", out.resolve())


if __name__ == "__main__":
    main()

"""Data loading / splitting shared by the training scripts."""
import json
from ast import literal_eval
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_arxiv(csv_path, max_rows=None) -> pd.DataFrame:
    """Read the arXiv CSV (columns: titles, terms, abstracts) and drop duplicate titles."""
    df = pd.read_csv(csv_path)
    missing = {"titles", "terms", "abstracts"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")
    df = df[~df["titles"].duplicated()].reset_index(drop=True)
    if max_rows:
        df = df.head(max_rows)
    return df


def prepare_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Drop label combinations that occur only once, then turn "['cs.CV', 'cs.LG']" into real lists."""
    out = df.groupby("terms").filter(lambda x: len(x) > 1).copy()
    out["terms_raw"] = out["terms"]  # kept for stratified splitting
    out["terms"] = out["terms"].apply(literal_eval)
    return out


def split_dataset(df_filtered: pd.DataFrame, test_split: float = 0.1, seed: int = 42):
    """90% train / 5% validation / 5% test, stratified on the label combination."""
    train_df, rest_df = train_test_split(
        df_filtered, test_size=test_split, stratify=df_filtered["terms_raw"], random_state=seed)
    val_df = rest_df.sample(frac=0.5, random_state=seed)
    test_df = rest_df.drop(val_df.index)
    return train_df, val_df, test_df


def write_versions(out_dir) -> dict:
    """Record library versions next to the artifacts so the API can warn about mismatches."""
    import importlib.metadata as md

    path = Path(out_dir) / "versions.json"
    versions = json.loads(path.read_text()) if path.exists() else {}
    # (key, distribution names to try): the CPU-only TensorFlow wheel is called "tensorflow-cpu"
    for key, dists in (("tensorflow", ("tensorflow", "tensorflow-cpu")), ("keras", ("keras",)),
                       ("numpy", ("numpy",)), ("sentence-transformers", ("sentence-transformers",)),
                       ("torch", ("torch",))):
        for dist in dists:
            try:
                versions[key] = md.version(dist).split("+")[0]
                break
            except md.PackageNotFoundError:
                continue
    path.write_text(json.dumps(versions, indent=2))
    return versions

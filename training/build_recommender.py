"""Embed all paper titles for the recommender.

    python -m training.build_recommender --csv data/arxiv_data_210930-054931.csv --out artifacts

Outputs in --out: embeddings.pkl, titles.pkl, meta.json, versions.json
"""
import argparse
import json
import pickle
from pathlib import Path

from sentence_transformers import SentenceTransformer

from app.config import DEFAULT_REC_MODEL
from training.data_utils import load_arxiv, write_versions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--model", default=DEFAULT_REC_MODEL)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-rows", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = load_arxiv(args.csv, args.max_rows)
    titles = df["titles"].drop_duplicates().astype(str).tolist()
    print(f"Embedding {len(titles)} titles with {args.model} ...")

    model = SentenceTransformer(args.model)
    embeddings = model.encode(titles, batch_size=args.batch_size, show_progress_bar=True)
    print("embeddings shape:", embeddings.shape)

    with open(out / "embeddings.pkl", "wb") as f:
        pickle.dump(embeddings, f)
    with open(out / "titles.pkl", "wb") as f:
        pickle.dump(titles, f)
    (out / "meta.json").write_text(json.dumps({"rec_model": args.model}, indent=2))

    print("versions:", write_versions(out))
    print("Saved to", out.resolve())


if __name__ == "__main__":
    main()

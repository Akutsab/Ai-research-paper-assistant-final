# AI Research Paper Assistant

Demo(walkthrough)-https://drive.google.com/file/d/1QCf8_pNpV6LDdVeTePGd6Q9Hk_f-ZGrR/view?usp=sharing


Classify arXiv categories, recommend similar papers, and chat with uploaded papers, served as a **FastAPI** app in **Docker**.

| Feature | Tech |
|---|---|
| Multi-label category classifier (TF-IDF bigrams → MLP) | TensorFlow / Keras |
| Similar-paper recommender (title embeddings + cosine similarity) | SentenceTransformers |
| Q&A over uploaded PDFs with citations and follow-up memory | LangChain, Chroma, Gemini |
| Hybrid retrieval (BM25 + embeddings, Reciprocal Rank Fusion) and tool calling | rank-bm25, LangChain tools |
| REST API + container | FastAPI, Docker |

## Project layout

```
app/                     the service (CPU inference only)
  main.py                FastAPI routes
  schemas.py             request / response models
  config.py, prompts.py  settings and LLM prompts
  services/
    classifier.py        loads classifier_full.keras, predicts categories
    recommender.py       loads title embeddings, cosine-similarity search
    rag.py               PDF indexing, BM25 + vector hybrid retrieval, cited answers
    tools.py             LangChain tools + tool-calling loop
    assistant.py         ties it all together (upload -> classify -> recommend -> index -> chat)
  utils/text.py          cleaning, abstract extraction, helpers
training/                heavy jobs, run in Colab (GPU)
  train_classifier.py
  build_recommender.py
  data_utils.py
notebooks/
  Colab_Train_and_Export.ipynb      <- the notebook you run in Colab
  Colab_All_In_One_Standalone.ipynb <- single-file version of everything, no project needed
tests/                   pytest suite (no GPU, no API key, no model downloads needed)
artifacts/               trained model files go here (filled from Colab)
data/                    arXiv CSV, uploaded PDFs, Chroma index
Dockerfile, docker-compose.yml, requirements*.txt, .env.example
```

## Workflow (no GPU needed on your laptop)

**1. Train in Colab.** Open `notebooks/Colab_Train_and_Export.ipynb` in Colab (GPU runtime), upload this project as a zip plus the arXiv CSV, and run the cells. It trains the classifier, embeds the titles, and downloads `artifacts.zip`.

**2. Put the artifacts in place.** Unzip `artifacts.zip` into `artifacts/` so you have:

```
artifacts/classifier_full.keras   vocab.pkl   embeddings.pkl   titles.pkl   meta.json   versions.json
```

**3. Run with Docker.**

```bash
cp .env.example .env            # add your GOOGLE_API_KEY
docker compose up --build       # first build is slow (TensorFlow + PyTorch)
```

Open http://localhost:8000/docs.

**Or run without Docker** (Python 3.11 or 3.12):

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | status, indexed paper/chunk counts |
| POST | `/papers` | upload PDF(s): indexes them, predicts categories, recommends similar papers |
| GET / DELETE | `/papers`, `/papers/{name}` | list / remove indexed papers |
| POST | `/classify` | `{"text": "<abstract>"}` → categories + probabilities |
| POST | `/recommend` | `{"query": "<title or abstract>", "k": 5}` |
| POST | `/chat` | `{"question": "...", "mode": "hybrid" or "mmr", "use_tools": false, "session_id": "me"}` |
| POST | `/chat/reset` | clear a session's memory |

```bash
curl -X POST localhost:8000/papers -F "files=@my_paper.pdf"
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"question": "What is the main contribution?"}'
curl -X POST localhost:8000/chat -H "Content-Type: application/json" \
     -d '{"question": "Which categories fit my papers and what should I read next?", "use_tools": true}'
```

`/classify` and `/recommend` need no Gemini key. **`/chat` uses the caller's own key** ("bring your own key"):
send it in the `X-Gemini-Key` header (free keys: https://aistudio.google.com/apikey). It is used for that one
request and never stored or logged, so you never pay for other people's usage. On the `/docs` page the header
shows up as a field under `/chat`.

```bash
curl -X POST localhost:8000/chat -H "X-Gemini-Key: <their key>" -H "Content-Type: application/json" \
     -d '{"question": "What is the main contribution?"}'
```

For private local use you can instead put `GOOGLE_API_KEY` in `.env` and set `REQUIRE_USER_KEY=false`.
Set `API_KEY` in `.env` to additionally protect every endpoint with a shared password (`X-API-Key` header).

Note: uploaded papers go into one shared index, so every caller can chat over every uploaded paper.
That is fine for a demo; for private documents you would add per-user collections.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Covers text utilities, the API (with a fake assistant), indexing / hybrid retrieval / persistence (fake embeddings and a fake LLM), the tool-calling loop, and a tiny end-to-end train → save → reload → predict run.

## Troubleshooting

- **"Model was trained with tensorflow X"** warning, or the model fails to load: Docker installed a different TensorFlow than Colab used. Check `artifacts/versions.json` and pin that version in `requirements.txt` (`tensorflow-cpu==X`).
- **`/chat` returns 401**: no `X-Gemini-Key` header was sent, or Gemini rejected the key. **502** means the Gemini call itself failed.
- **Changed the model in Colab?** Replace the files in `artifacts/` and restart the container; no rebuild needed.
- **Re-uploading a paper** with the same filename replaces the old copy instead of duplicating it.

## Notes on the metrics

`binary_accuracy` is computed per label slot and most slots are 0, so it looks very high. Training also reports **micro-F1** and **exact-match accuracy** (`artifacts/metrics.json`), which are the stricter numbers to quote.

## Run locally with a public link

Requirements: Python 3.12, the model files in `artifacts/`, a `.env` file (copy `.env.example`), Flutter (for the web UI) and cloudflared.

Install dependencies:

```bash
pip install -r requirements.txt
```

Build the web UI (once, and again after UI changes):

```bash
cd paper_assistant_ui
flutter build web --release --base-href /ui/
cd ..
```

Terminal 1, start the API:

```bash
python -m uvicorn app.main:app --port 8000
```

Terminal 2, create a public link:

```bash
cloudflared tunnel --url http://localhost:8000
```

- Web UI: `https://<your-link>.trycloudflare.com/ui/`
- API docs: `https://<your-link>.trycloudflare.com/docs`

Chat needs your own Gemini API key, entered in the UI's Settings.
The link changes on every restart and works only while both terminals are running.

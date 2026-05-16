# Transcription Search Engine — Setup & Run Guide

## Project layout

```
Transcriptions_search_engine/
├── data/db/
│   ├── transcriptions.db    # Input: raw Hindi ASR transcripts
│   └── chunks.db            # Step 1 output: translated retrieval units
├── vector_store/            # Step 2 output: FAISS, BM25, SymSpell, manifest
├── transcriptions_search/   # Core library + routes.py (API + create_app)
├── app.py                   # CLI entry point + `python app.py serve`
├── requirements.txt
└── .env                     # Optional: HF_TOKEN, model overrides
```

---

## Step 1 — Install dependencies

Use Python 3.10+ (recommended: 3.10 or 3.12).

```bash
cd /home/mediaplanet/Projects/Transcriptions_search_engine

# Create and activate a virtual environment (recommended)
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch first (GPU example for CUDA 12)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies
pip install -r requirements.txt
```

CPU-only PyTorch:

```bash
pip install torch torchvision torchaudio
pip install -r requirements.txt
```

---

## Step 2 — Configure Hugging Face (for translation)

IndicTrans2 is a gated model. Either:

1. Add to `.env` in the project root:

   ```
   HF_TOKEN=your_huggingface_token
   ```

2. Or log in once:

   ```bash
   huggingface-cli login
   ```

Accept the model terms on the [IndicTrans2 model page](https://huggingface.co/ai4bharat/indictrans2-indic-en-1B) before the first build.

---

## Step 3 — Place your source database

Put your ASR archive at:

```
data/db/transcriptions.db
```

The DB must have a `transcriptions` table with `file_status = 'success'` rows and a JSON `content` column of Hindi segments.

---

## Step 4 — Build chunks.db (translate Hindi → English)

This reads `transcriptions.db`, merges ASR segments into retrieval units, translates them with IndicTrans2, and writes `data/db/chunks.db`.

**CLI:**

```bash
python app.py build-chunks
```

**API** (start the server first — Step 6):

```bash
curl -X POST http://localhost:5001/build/chunks
```

First run also creates `.venv_translate/` for the isolated translation environment. This step is the slowest (GPU helps).

---

## Step 5 — Build the vector store

This reads `chunks.db`, embeds English text with BGE-m3, and writes indexes under `vector_store/`:

| File | Purpose |
|------|---------|
| `dense.faiss` | Dense vector index |
| `meta.jsonl` | Unit metadata |
| `bm25.pkl` | Lexical (BM25) index |
| `symspell_dict.txt` | Query spell correction |
| `sentences.jsonl` | Sentence-level extraction index |
| `manifest.json` | Build metadata / model guard |

**CLI:**

```bash
python app.py build-vector-store
```

**API:**

```bash
curl -X POST http://localhost:5001/build/vector-store
```

**Both steps in one command:**

```bash
python app.py build
# or
curl -X POST http://localhost:5001/build
```

---

## Step 6 — Start the API server

```bash
python app.py serve
```

Server listens on `http://0.0.0.0:5001` (change with `PORT=8080` in `.env`).

**Check health:**

```bash
curl http://localhost:5001/health
```

---

## Step 7 — Search

**CLI:**

```bash
python app.py query "What did the minister say about the budget?"
python app.py query --json --top-k 3 "election results"
```

**API:**

```bash
curl -X POST http://localhost:5001/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What did the minister say about the budget?", "top_k": 5}'
```

**Debug** (raw scores, no relevance floor):

```bash
curl -X POST http://localhost:5001/debug \
  -H "Content-Type: application/json" \
  -d '{"query": "budget announcement", "top_k": 10}'
```

---

## API endpoints summary

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Server + index status |
| `POST` | `/build/chunks` | Create `chunks.db` from `transcriptions.db` |
| `POST` | `/build/vector-store` | Build `vector_store/` from `chunks.db` |
| `POST` | `/build` | Run both build steps |
| `POST` | `/search` | Search (`{"query": "...", "top_k": 5}`) |
| `POST` | `/debug` | Raw retrieval scores |

All routes are defined in `transcriptions_search/routes.py`.

---

## Rebuilding after new transcriptions

1. Update `data/db/transcriptions.db`
2. `python app.py build-chunks` (re-translates everything)
3. `python app.py build-vector-store` (rebuilds indexes)

Or call both via `python app.py build` / `POST /build`.

---

## Common issues

| Problem | Fix |
|---------|-----|
| `chunks.db not found` | Run `build-chunks` before `build-vector-store` |
| `not_ready` on `/health` | Run `build-vector-store` |
| `Embedding model mismatch` | Rebuild vector store after changing `EMBEDDING_MODEL` in config |
| Translation fails / OOM | Lower `TRANSLATE_BATCH` in `.env` (default `4`) |
| `python: command not found` | Use `python3` or activate your pyenv/venv |

---

## Environment variables (optional)

| Variable | Default | Description |
|----------|---------|-------------|
| `SOURCE_DB` | `data/db/transcriptions.db` | Input database |
| `CHUNKS_DB` | `data/db/chunks.db` | Translated units database |
| `VECTOR_STORE_DIR` | `vector_store/` | Index output directory |
| `HF_TOKEN` | — | Hugging Face API token |
| `EMBEDDING_MODEL` | `BAAI/bge-m3` | Dense embedding model |
| `INDICTRANS_MODEL` | `ai4bharat/indictrans2-indic-en-1B` | Translation model |
| `PORT` | `5001` | Flask server port |

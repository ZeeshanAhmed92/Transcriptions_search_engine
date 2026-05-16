# Hindi News RAG — How to Run

## Project Structure

```
your-project/
├── transcriptions.db     ← your input (already exists)
├── config.py             ← all settings
├── pipeline.py           ← builds the vector store
├── retriever.py          ← search logic (used by app.py)
├── app.py                ← Flask API server
└── requirements.txt
```

These files are auto-generated (you don't create them):
```
super_chunks.db           ← created by pipeline.py
rag_index.faiss           ← created by pipeline.py
rag_index_meta.json       ← created by pipeline.py
```

---

## Step 1 — Install dependencies

```bash
pip install flask numpy sentence-transformers faiss-cpu
```

If you have a CUDA GPU (faster embeddings):
```bash
pip install flask numpy sentence-transformers faiss-gpu
```

---

## Step 2 — Build the vector store

**Run this once.** Run it again only when you add new transcriptions.

```bash
python pipeline.py
```

What it does:
- Reads `transcriptions.db`
- Merges 30-second ASR segments into 2.5-minute super-chunks
- Embeds every chunk using `multilingual-e5-base`
- Saves `super_chunks.db`, `rag_index.faiss`, `rag_index_meta.json`

Expected output:
```
2026-05-13  Building super-chunks  (window=6, step=3)
2026-05-13  Found 8 transcription(s) to process
2026-05-13    1100.mpd.mp4  →  48 super-chunks
2026-05-13    1200.mpd.mp4  →  48 super-chunks
...
2026-05-13  Done — 384 super-chunks written to super_chunks.db
2026-05-13  Loading embedding model: intfloat/multilingual-e5-base
2026-05-13  Embedding 384 chunks …
2026-05-13  FAISS index saved → rag_index.faiss  (384 vectors, dim=768)
```

Time: ~3 minutes on CPU, ~30 seconds on GPU.
The embedding model (~270 MB) downloads automatically on first run.

---

## Step 3 — Start the API server

```bash
python app.py
```

Expected output:
```
2026-05-13  Cached vector index loaded on startup
2026-05-13  Server listening on port 5001
```

The server runs on `http://localhost:5001`

---

## Step 4 — Make queries

### Check server is running

```bash
curl http://localhost:5001/health
```

### Query (your main endpoint)

```bash
curl -X POST http://localhost:5001/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Vijay Tamil Nadu oath ceremony"}'
```

```bash
curl -X POST http://localhost:5001/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Iran Trump tension drones", "top_k": 4}'
```

### Response format

```json
{
  "query": "Vijay Tamil Nadu oath ceremony",
  "total": 6,
  "summary": "Thalapathi Vijay was sworn in as Tamil Nadu's 9th Chief Minister...",
  "chunks": [
    {
      "rank": 1,
      "score": 0.8921,
      "channel": "AajTak",
      "filename": "1100.mpd.mp4",
      "date": "20260510",
      "broadcast_start": "11:02:30",
      "broadcast_end":   "11:05:05",
      "start_sec": 150.0,
      "end_sec":   305.0,
      "hindi_text":   "तमिलनाडु के नए सीएम बने थलापति विजय...",
      "english_text": "Thalapathi Vijay was sworn in as Tamil Nadu's new CM..."
    }
  ]
}
```

### Rebuild vector store (after adding new transcriptions)

```bash
curl -X POST http://localhost:5001/build
```

---

## Configuration

All settings are in `config.py`. The important ones:

| Setting | Default | Change when... |
|---|---|---|
| `SOURCE_DB` | `transcriptions.db` | your DB file has a different name |
| `LLM_MODEL` | `deepseek-r1:8b` | you want a different Ollama model |
| `TOP_K` | `6` | you want more or fewer results per query |
| `OLLAMA_URL` | `http://localhost:11434/...` | Ollama runs on a different machine |
| `PORT` | `5001` | port 5001 is already in use |

You can also set these as environment variables without editing the file:
```bash
LLM_MODEL=llama3.2 TOP_K=8 python app.py
```

---

## Ollama setup (for translations + summary)

The server works without Ollama — you will get Hindi chunks back but no English
translation and no summary. To enable translations:

```bash
# Install Ollama: https://ollama.com
ollama pull deepseek-r1:8b     # or any model you prefer
ollama serve                   # start Ollama (usually auto-starts)
```

Then start `python app.py` normally.

---

## Common problems

**`Vector store not found` error on startup**
→ You haven't run Step 2 yet. Run `python pipeline.py` first.

**`sentence_transformers` not found**
→ Run `pip install sentence-transformers`

**`faiss` not found**
→ Run `pip install faiss-cpu`

**Ollama translation not working**
→ Check Ollama is running: `curl http://localhost:11434/api/tags`
→ Check the model is pulled: `ollama list`
→ The server still works without it — Hindi text is returned, English is skipped.

**Port already in use**
→ Change `PORT = 5001` in `config.py` to any free port.

**Slow embedding on first run**
→ The model downloads once (~270 MB). Subsequent runs use the cached model.
→ Once `rag_index.faiss` exists, `pipeline.py` is not needed again unless data changes.

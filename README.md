<div align="center">

# 🔎 Cross-Lingual Search Engine for TV News Transcripts

**Ask questions in English and find exactly where they were discussed in Hindi TV news broadcasts, using translation, hybrid retrieval and reranking.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-REST%20API-000000?style=flat-square&logo=flask&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-GPU-0467DF?style=flat-square)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![IndicTrans2](https://img.shields.io/badge/IndicTrans2-Hindi%E2%86%92English-orange?style=flat-square)
![BGE-M3](https://img.shields.io/badge/Embeddings-BGE--M3-blueviolet?style=flat-square)

</div>

---

## 📌 Overview

Speech-to-text systems produce huge archives of **Hindi** broadcast transcripts, but analysts search in **English**. This engine closes that gap: it translates the archive, indexes it with **dense and lexical search**, and answers natural-language queries such as *"What did the minister say about the budget?"* with the most relevant passages. It is exposed through both a CLI and a REST API.

## ✨ Highlights

- 🌐 **Cross-lingual**: ASR segments are merged into retrieval units and translated Hindi → English with **IndicTrans2** (ai4bharat, 1B)
- 🧲 **Hybrid retrieval**: **BGE-M3** dense vectors in **FAISS** combined with **BM25** keyword search, so both meaning and exact names are covered
- 🏅 **Reranking**: a cross-encoder reranks candidates for precision
- ✍️ **Query spell-correction**: a **SymSpell** dictionary built from the corpus fixes misspelled names and brands
- 🧾 **Sentence-level extraction**: returns the exact sentences that answer the query, not just whole chunks
- 🛡️ **Production details**: an isolated translation environment, a build manifest that guards against embedding-model mismatches, health checks and a debug endpoint

## 🏗️ Architecture

```text
 transcriptions.db (Hindi ASR)
        │  build-chunks: merge segments ─► IndicTrans2 Hindi→English
        ▼
 chunks.db (English retrieval units)
        │  build-vector-store
        ▼
 vector_store/  ─ dense.faiss (BGE-M3) · bm25.pkl · symspell_dict.txt · sentences.jsonl · manifest.json
        │
        ▼
 Query ─► spell-correct ─► hybrid FAISS + BM25 ─► cross-encoder rerank ─► top results
```

## 🔌 API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Server and index status |
| `POST` | `/build/chunks` | Translate the source DB into `chunks.db` |
| `POST` | `/build/vector-store` | Build the FAISS, BM25 and SymSpell indexes |
| `POST` | `/build` | Run both build steps |
| `POST` | `/search` | Search: `{"query": "...", "top_k": 5}` |
| `POST` | `/debug` | Raw retrieval scores for tuning |

## 🚀 Getting Started

```bash
python3 -m venv .venv && source .venv/bin/activate

# PyTorch first (CUDA 12 example; use plain `pip install torch` for CPU)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# IndicTrans2 is a gated model: accept its terms on Hugging Face, then
huggingface-cli login            # or set HF_TOKEN in .env

# Place the ASR archive at data/db/transcriptions.db, then build and serve
python app.py build              # translate + index
python app.py serve              # http://localhost:5001

# Query from the CLI
python app.py query "What did the minister say about the budget?"
```

The full step-by-step guide, environment variables and troubleshooting are in [`GUIDE.md`](GUIDE.md).

## 🧰 Tech Stack

Python · Flask · PyTorch · Hugging Face Transformers · IndicTrans2 · BGE-M3 (sentence-transformers) · FAISS · BM25 · SymSpell · SQLite

---

<div align="center">

Built by **[Zeeshan Ahmed](https://github.com/ZeeshanAhmed92)** · AI Engineer · [LinkedIn](https://www.linkedin.com/in/zeeshanahmed2015)

</div>

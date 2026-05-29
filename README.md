# GitHub RAG — Claude Code Codebase Q&A

Ask natural-language questions about the Claude Code source code. Answers are grounded in the actual repository, with retrieved source chunks shown alongside every response.

> **Disclaimer:** The Claude Code source code is the property of Anthropic PBC. It became publicly available on March 31, 2026 via an accidental sourcemap exposure in their npm registry. This project uses it solely for educational and research purposes. See the [original leak discussion](https://github.com/chauncygu/collection-claude-code-source-code) for context.

## Architecture

```
Claude Code Source (v2.1.88, ~163k lines of TypeScript)
         │
         ▼
  File Extraction (.ts · .tsx · .js · .md · .yml)
         │
         ▼
  Code-Aware Chunking
  ├─ .py         split at def / class boundaries
  ├─ .ts / .js   split at export / const / function boundaries
  └─ other       fixed-size overlapping windows
         │
         ▼
  Embedding — all-mpnet-base-v2 (768-dim, fully offline)
         │
         ▼
  ChromaDB — persistent local vector store
         │
         ▼
  Query → Embed → ANN Search → Top-N Chunks → Claude API → Answer
```

## What it demonstrates

| | |
|---|---|
| Chunking | Code-aware: splits at language-specific declaration boundaries to keep each chunk semantically whole |
| Embedding | `all-mpnet-base-v2` — 768-dim, runs locally with no API cost |
| Vector store | ChromaDB — persistent local storage, batch upsert |
| Retrieval | ANN search, top-3 results |
| LLM integration | Claude API with source-grounded prompting and file attribution |
| UI | Streamlit — answer + retrieved source chunks side by side |

## Quickstart

**Prerequisites:** Python 3.10+, [Anthropic API key](https://console.anthropic.com)

```bash
git clone https://github.com/rovantalani/github-rag.git
cd github-rag
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY
```

**Ingest** (run once — clones the repo, chunks files, embeds and stores in ChromaDB):

```bash
jupyter lab   # open and run 01_ingest.ipynb
```

**Query:**

```bash
streamlit run app.py
```

Open http://localhost:8501.

> `SAMPLE_SIZE = 500` in the notebook gives a fast demo (~1 min). Set to `None` to index all ~77k chunks.

## File structure

```
github-rag/
├── 01_ingest.ipynb    # pipeline: clone → chunk → embed → store
├── app.py             # Streamlit Q&A UI
├── requirements.txt
├── .env.example
└── .gitignore
```

`chromadb/`, `repos/`, `venv/` are gitignored — rebuild via the notebook.

## Design decisions

**Code-aware chunking over fixed-size splitting**  
Fixed-size chunkers cut files mid-declaration — a large constant array gets fragmented across 5+ chunks, and the LLM sees lists of values with no variable name to anchor them. Splitting at `export`/`const`/`function`/`class` boundaries keeps each declaration self-contained.

**Local embeddings**  
`all-mpnet-base-v2` runs offline: zero API cost during ingestion, deterministic output, 768-dim vectors with noticeably stronger retrieval quality than the smaller `all-MiniLM-L6-v2` — particularly for distinguishing between different code constructs and file types.

**ChromaDB**  
Zero-infrastructure local vector store — no running server required. Drop-in swap for Pinecone, Qdrant, or Weaviate for a hosted deployment.

**Source attribution**  
The prompt requires Claude to cite files; the UI shows the raw retrieved chunks. Makes hallucination easy to spot.
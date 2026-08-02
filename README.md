# Nexus Search Engine

> A production-quality search engine built **from scratch** — custom inverted index, BM25 ranking, phrase search, and fuzzy matching — over 200,000 Simple English Wikipedia articles.

Built as a final-year project to demonstrate deep systems engineering skills to big-tech recruiters.

---

## Architecture

```
Wikipedia XML Dump
      │
      ▼ (streaming SAX parse)
[Ingestion Pipeline]
  tokenize → lowercase → stopword removal → Porter stemmer
      │
      ├──► PostgreSQL  (document metadata: id, title, url, raw_text, doc_length)
      └──► On-disk Inverted Index
             SPIMI: in-memory accumulator → flush segments → k-way merge
             Binary format: VByte-compressed postings (doc_id delta + tf + position deltas)
             Term dictionary: dict.bin (sorted, byte-offset index)
             Memory-mapped reads (mmap) for OS-level caching

[FastAPI Server]  ←──► Redis (query cache, SHA-256 key, TTL=300s)
      │
      ▼
[React + TypeScript Frontend]
  search bar, autocomplete, BM25 score display, query time badge, pagination
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 20+
- PostgreSQL 16
- Redis 7
- Docker (optional)

### Option A: Docker Compose (recommended)

```bash
# Clone / enter the project
cd SerchEngineee

# Start all services
docker-compose up -d

# Download the dataset (Simple English Wikipedia, ~250MB)
mkdir -p indexer/data/raw
# Copy your dump file to: indexer/data/raw/simplewiki-latest-articles.xml.bz2
# Download from: https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2

# Run ingestion (inside the api container)
docker-compose exec api python -m searchengine.ingestion.ingest

# Frontend: http://localhost:3000
# API docs:  http://localhost:8000/docs
```

### Option B: Local Development

```bash
# 1. Backend setup
cd indexer
python -m venv .venv
.venv\Scripts\activate       # Windows
pip install -e ".[dev]"

# 2. Copy and fill in environment variables
cp .env.example .env
# Edit .env with your PostgreSQL and Redis connection details

# 3. Download Wikipedia dump
mkdir -p data/raw
# Download simplewiki-latest-pages-articles.xml.bz2 from dumps.wikimedia.org/simplewiki/latest/

# 4. Run ingestion (creates index + populates PostgreSQL)
python -m searchengine.ingestion.ingest

# Optional: limit to 5000 articles for testing
python -m searchengine.ingestion.ingest --max-articles 5000

# 5. Start API server
uvicorn searchengine.api.main:app --reload --port 8000

# 6. Frontend
cd ../frontend
npm install
npm run dev        # http://localhost:3000
```

---

## Dataset

**Simple English Wikipedia** — ~200,000 articles, ~500MB uncompressed.

Download: `https://dumps.wikimedia.org/simplewiki/latest/simplewiki-latest-pages-articles.xml.bz2`

Why this dataset?
- Rich enough to demonstrate BM25 ranking quality across many topics
- Small enough to index fully on a laptop (8–16 GB RAM, ~2GB index)
- Freely available, well-structured XML
- Good for a demo: nearly everyone can understand the search results

---

## Query Syntax

| Syntax | Example | Meaning |
|--------|---------|---------|
| Keywords | `machine learning` | AND search (all terms must appear) |
| OR | `python OR ruby` | Either term |
| Phrase | `"machine learning"` | Exact phrase (uses position lists) |
| Fuzzy | `machien~2` | Within edit distance 2 |
| Exclude | `java -javascript` | Must contain java, must not contain javascript |

---

## Running Tests

```bash
cd indexer
pip install -e ".[dev]"
pytest tests/ -v --cov=searchengine --cov-report=term-missing
```

---

## Benchmarks

```bash
# Start the API first
uvicorn searchengine.api.main:app --port 8000

# Run the full benchmark suite
python benchmarks/run_benchmarks.py --api http://localhost:8000 --queries benchmarks/eval_queries.json
```

Outputs:
- P@1, P@5, P@10, MRR (ranking quality)
- p50, p95, p99 query latency
- Cache hit vs miss speedup factor

---

## Key Design Decisions

### Why Python over Node.js?
Python wins for the indexer: mature NLP libraries (PyStemmer C-extension, lxml SAX), `struct`/`mmap` for efficient binary I/O, and decades of IR tooling.

### Why BM25 over TF-IDF?
1. **TF saturation**: BM25 caps TF contribution logarithmically (documents with 100 mentions aren't 10× more relevant than 10 mentions)
2. **Length normalisation**: The `b` parameter penalises verbosity; plain TF-IDF has no equivalent
3. **IDF smoothing**: The `+0.5` prevents negative scores for very common terms

### Why SPIMI for index construction?
Memory-bounded: flush segments to disk when the in-memory postings hit a threshold, then k-way merge. This scales to arbitrarily large corpora without running out of RAM.

### Why VByte compression?
For typical posting list delta distributions (median delta ~10), VByte achieves 1 byte per value vs 4 bytes for fixed ints — 4× compression, with O(n) decode speed.

### Why mmap for index reads?
Memory-mapped I/O delegates caching to the OS page cache. Hot terms are served from RAM automatically; cold terms are fetched from disk on demand. No manual LRU cache needed.

### Why trigrams for fuzzy matching?
Full-vocabulary Levenshtein scan is O(V × L²) — too slow for a 500K-term vocabulary. Trigram pre-filtering reduces candidates to ~hundreds, then we run exact DP on those.

---

## What changes at 100× scale?

| Component | Current | 100× Solution |
|-----------|---------|---------------|
| Term dictionary | In-RAM Python dict (~50MB) | Disk B-tree / MPHF / Redis |
| Segment merging | Single-machine k-way | Distributed MapReduce |
| VByte posting lists | Per-term VByte | PForDelta for high-df terms |
| FastAPI | 1 worker | Gunicorn multi-worker + shared mmap |
| PostgreSQL doc_length | DB query | Memory-mapped uint32 array |
| Fuzzy trigram index | In-RAM dict | Redis / disk-backed |

---

## File Structure

```
SerchEngineee/
├── indexer/
│   ├── searchengine/
│   │   ├── config.py              # Centralised settings (pydantic-settings)
│   │   ├── pipeline/              # tokenizer, stopwords, stemmer, preprocessor
│   │   ├── index/                 # vbyte, postings, segment, merger, reader
│   │   ├── ranking/               # BM25 scorer
│   │   ├── query/                 # parser, phrase, fuzzy, executor
│   │   ├── ingestion/             # wiki_parser, ingest pipeline
│   │   ├── db/                    # SQLAlchemy models + session
│   │   └── api/                   # FastAPI app + routes + Redis cache
│   └── tests/                     # pytest test suite
├── frontend/
│   └── src/
│       ├── api/client.ts          # Typed API client
│       ├── components/            # SearchBar, ResultCard, Pagination, Skeleton
│       ├── pages/                 # HomePage, ResultsPage
│       └── App.tsx                # Client-side router
├── benchmarks/
│   ├── eval_queries.json          # 50-query evaluation set
│   └── run_benchmarks.py          # P@K, MRR, latency benchmark runner
└── docker-compose.yml
```

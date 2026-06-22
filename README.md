# GraphRAG From Scratch

> A hand-built hybrid Retrieval-Augmented Generation pipeline over the StackOverflow Python corpus, with a knowledge graph for multi-hop reasoning — built end-to-end on **free-tier Kaggle**.

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Free%20Tier-20BEFF.svg)](https://www.kaggle.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Status](https://img.shields.io/badge/status-complete-success.svg)]()

---

## Table of Contents

- [What This Project Is](#what-this-project-is)
- [Headline Results](#headline-results)
- [Architecture Overview](#architecture-overview)
- [Repository Structure](#repository-structure)
- [Published Kaggle Datasets](#published-kaggle-datasets)
- [Quick Start](#quick-start)
- [Notebook-by-Notebook Walkthrough](#notebook-by-notebook-walkthrough)
- [Key Design Decisions](#key-design-decisions)
- [Evaluation](#evaluation)
- [Known Limitations](#known-limitations)
- [Tech Stack](#tech-stack)
- [Citing / Reproducing](#citing--reproducing)
- [License](#license)

---

## What This Project Is

This is an **end-to-end implementation** of GraphRAG — Retrieval-Augmented Generation augmented with a knowledge graph — built **from scratch in Python and NumPy**, designed to run entirely on the **Kaggle free tier** (no paid APIs, no leased GPUs, no external services).

Every algorithmic component below the deep-learning runtime layer is implemented by hand:

- **HTML splitter** (separates prose from code) using only `html.parser`
- **Three chunking strategies** (fixed-window, sentence-aware, semantic) for comparison
- **Code-aware tokenizer** that preserves dotted identifiers like `pandas.merge`
- **BM25 inverted index** with the Okapi formula and a compact NumPy storage format
- **Dense retrieval** via plain matrix multiplication (no FAISS)
- **Knowledge graph** with four typed edges (MENTIONS, CO_OCCURS_WITH, ANSWERS, CONTAINS_CODE)
- **Reciprocal Rank Fusion** for hybrid retrieval
- **Multi-strategy graph expansion** (structural + entity-hub) with hub-degree filtering
- **Cross-encoder reranking** with accepted-answer boost
- **Confidence-based refusal gate** to prevent fabricated answers
- **Citation tracking** with regex-based source extraction
- **Two-layer evaluation** (CE-judged automated metrics + manual rubric)

Library implementations are used only for the deep neural network forward passes (sentence-transformers, transformers, torch) — not for the algorithms we're teaching.

---

## Headline Results

Evaluated on 10 diagnostic queries over the V2 sentence-aware chunks (199,752 chunks):

| Metric | Value | What It Means |
|---|---|---|
| **MRR** | **0.80** | First relevant chunk at rank 1 for 8/10 queries |
| **Hit@8** | **0.80** | 8/10 queries surfaced ≥1 relevant chunk in top-8 |
| **Precision@5** | 0.520 | 52% of top-5 retrieved are relevant |
| **nDCG@8** | 0.490 | Ranking quality is mid-range — long-tail improvement opportunity |
| **Citation rate** | **100%** | Every generated answer cites at least one source |
| **Citation accuracy** | 0.778 | 78% of citations point to CE-relevant chunks |
| **Refusal correctness** | **90%** | Correct refuse/answer decision on 9/10 queries |
| **Manual rubric** | **84.6%** | 44 / 52 points across retrieval, faithfulness, response quality |
| **Latency P50** | 8.4 s | Dominated by generation (~97%) |
| **Latency P95** | 17.5 s | Longest hit `max_new_tokens=400` |

> A 60–70 page theoretical writeup of the full project is available as a Word document — see `docs/` if you generate one locally, or read the per-notebook walkthrough below.

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────┐
│                    Five-Notebook Pipeline                        │
└──────────────────────────────────────────────────────────────────┘

  NB-00  ──┐ download models (BGE-small + cross-encoder)
           │ → publishes:  tanmay0483/graphrag-models
           ▼
  NB-01  ──┐ ingest StackOverflow CSVs → 3 chunk variants
           │ → publishes:  tanmay0483/graphrag-chunks   (V1/V2/V3)
           ▼
  NB-02  ──┐ extract Python entities → build knowledge graph
           │ → publishes:  tanmay0483/graphrag-graph    (V1/V2/V3)
           ▼
  NB-03  ──┐ build BM25 inverted index + dense embeddings
           │ → publishes:  tanmay0483/graphrag-indices  (V1/V2/V3)
           ▼
  NB-04   the query pipeline (no published artifact)
          ┌─────────────────────────────────────────────────────┐
          │  query → tokenize → BM25  ─┐                        │
          │                            ├→ RRF → graph expansion │
          │  query → embed   → dense  ─┘         │              │
          │                                      ▼              │
          │                            cross-encoder rerank     │
          │                                      │              │
          │                            refusal gate (CE ≥ 2.0)? │
          │                                      │              │
          │                            prompt construction      │
          │                                      │              │
          │                            Qwen2.5-1.5B generation  │
          │                                      │              │
          │                            citation tracking → out  │
          └─────────────────────────────────────────────────────┘
```

The query pipeline is **11 stages**: tokenize → BM25 retrieve → dense retrieve → RRF fusion → graph expansion → cross-encoder rerank → refusal gate → prompt construction → generation → citation extraction → response assembly.

---

## Repository Structure

```
graphrag-from-scratch/
├── notebooks/                          # The five Kaggle notebooks (run these on Kaggle)
│   ├── README.md                           # How to run them on Kaggle
│   ├── graphrag-nb-00-setup.ipynb          # Download models + publish manifest
│   ├── graphrag-nb-01-ingest-chunk.ipynb   # Ingest SO → V1/V2/V3 chunks
│   ├── graphrag-nb-02-build-graph.ipynb    # Entity extraction + graph build
│   ├── graphrag-nb-03-index.ipynb          # BM25 + dense embedding indices
│   └── graphrag-nb-04-query.ipynb          # End-to-end query + evaluation
│
├── src/graphrag/                       # The library code, packaged for reuse
│   ├── __init__.py
│   ├── tokenizer.py                        # Code-aware tokenizer (NB-03 / NB-04)
│   ├── chunking/                           # Three chunking strategies
│   │   ├── __init__.py
│   │   ├── html_splitter.py                # HTML → (prose, code_blocks)
│   │   ├── v1_fixed.py                     # Sliding-window baseline
│   │   ├── v2_sentence.py                  # Sentence-boundary aware
│   │   └── v3_semantic.py                  # Embedding-similarity boundaries
│   ├── graph/                              # Knowledge-graph construction
│   │   ├── __init__.py
│   │   ├── vocabularies.py                 # KNOWN_LIBS, AMBIGUOUS_LIBS, etc.
│   │   ├── entity_extraction.py            # AST + regex extractors
│   │   └── builder.py                      # build_graph() with all 4 edge types
│   ├── indexing/                           # BM25 + dense indices
│   │   ├── __init__.py
│   │   ├── bm25.py                         # Inverted index + scoring
│   │   ├── bm25_compact.py                 # NumPy compact-format I/O
│   │   └── dense.py                        # BGE-small embedding pipeline
│   └── query/                              # Retrieval + generation pipeline
│       ├── __init__.py
│       ├── retrieval.py                    # BM25 + dense search
│       ├── rrf.py                          # Reciprocal Rank Fusion
│       ├── graph_expansion.py              # Multi-strategy graph walks
│       ├── rerank.py                       # Cross-encoder reranking
│       ├── prompt.py                       # Prompt assembly
│       └── pipeline.py                     # End-to-end run_query() + refusal gate
│
├── tests/                              # Unit tests for the library
│   ├── conftest.py                         # Adds src/ to sys.path for tests
│   ├── test_tokenizer.py
│   ├── test_html_splitter.py
│   ├── test_bm25.py                        # Build + scoring + compact roundtrip
│   ├── test_rrf.py
│   └── test_entity_extraction.py
│
├── scripts/                            # Standalone scripts for one-off tasks
│   └── demo_query.py                       # Minimal CLI demo of the pipeline
│
├── docs/                               # Extended documentation
│   └── ARCHITECTURE.md                     # Deep dive on architectural choices
│
├── .github/workflows/                  # CI
│   └── tests.yml                           # Run pytest + ruff/black on push/PR
│
├── README.md                           # This file
├── CONTRIBUTING.md                     # How to contribute
├── LICENSE                             # MIT
├── pyproject.toml                      # Packaging + tool config (ruff, pytest, etc.)
├── requirements.txt                    # Runtime dependencies
├── requirements-dev.txt                # Dev dependencies
└── .gitignore                          # Standard Python + ML ignores
```

> **Note on dual structure:** The `notebooks/` folder contains the original Kaggle notebooks, which is what you run end-to-end on Kaggle's GPU. The `src/graphrag/` folder contains the same algorithms as importable Python modules — useful if you want to reuse components in your own project, write tests, or adapt the pipeline to a different corpus.

---

## Published Kaggle Datasets

All artifacts produced by the pipeline are public on Kaggle. Attach them to any new notebook to reproduce or extend the work:

| Dataset | Slug | Size | Contents |
|---|---|---|---|
| **Models** | [`tanmay0483/graphrag-models`](https://www.kaggle.com/datasets/tanmay0483/graphrag-models) | 215 MB | BGE-small-en-v1.5 + cross-encoder/ms-marco-MiniLM-L-6-v2 + `manifest.json` |
| **Chunks** | [`tanmay0483/graphrag-chunks`](https://www.kaggle.com/datasets/tanmay0483/graphrag-chunks) | ~290 MB | V1 fixed (187,355) + V2 sentence (199,752) + V3 semantic (214,370) chunks as Parquet |
| **Graph** | [`tanmay0483/graphrag-graph`](https://www.kaggle.com/datasets/tanmay0483/graphrag-graph) | ~135 MB | Three pickled adjacency-dict graphs with stats (V2 has 205,542 nodes / 402,893 edges / 5,790 entities) |
| **Indices** | [`tanmay0483/graphrag-indices`](https://www.kaggle.com/datasets/tanmay0483/graphrag-indices) | 658 MB | Compact NumPy BM25 postings + 384-dim L2-normalized dense embeddings, all three variants |

Total: **~1.3 GB** across four datasets.

---

## Quick Start

### Option A — Reproduce on Kaggle (recommended)

1. Sign up at [kaggle.com](https://www.kaggle.com/) (free).
2. Fork or upload `notebooks/graphrag-nb-04-query.ipynb` to a new Kaggle notebook.
3. In the right sidebar, **+ Add Input** → search and attach the four datasets above.
4. Set the accelerator to **GPU T4 x2** (free tier).
5. Run all cells. The pipeline loads in ~30 seconds and is ready to query.

```python
# Inside NB-04, after the setup cells:
answer = ask("how to merge two pandas dataframes")
print(answer)
```

### Option B — Rebuild Everything From Scratch

Run the notebooks in order: NB-00 → NB-01 → NB-02 → NB-03 → NB-04. Each notebook publishes its output as a Kaggle dataset that the next notebook consumes. Expect:

- NB-00: ~2 min (model download)
- NB-01: ~95 min (V3 semantic chunking embeds every sentence; V1/V2 are faster)
- NB-02: ~12 min (entity extraction + graph build across three variants)
- NB-03: ~25 min (BM25 + dense embedding pass across three variants)
- NB-04: instant after setup; per-query latency ~8 s

---

## Notebook-by-Notebook Walkthrough

### `NB-00` — Model Setup

Downloads two models from Hugging Face, validates them with a smoke test, and writes a `manifest.json`:

- **BGE-small-en-v1.5** — 33M-parameter bi-encoder, 384-dim L2-normalized output, used for dense retrieval.
- **cross-encoder/ms-marco-MiniLM-L-6-v2** — 80MB cross-encoder, used for reranking and as the refusal-gate confidence signal.

Why this notebook exists: subsequent notebooks have internet turned off and load models from the attached dataset. This decouples model acquisition from model use and makes the rest of the pipeline reproducible.

### `NB-01` — Ingest and Chunk

Reads the StackSample Python CSVs (1.26M rows), narrows to the **top 30,000 questions by score** + all attached answers (58,435 rows), and produces three parallel chunk variants:

| Variant | Strategy | Chunks | Mean tokens | Time |
|---|---|---|---|---|
| **V1** | Fixed-size sliding window (600 char, 100 stride) | 187,355 | 43.7 | ~6 min |
| **V2** | Sentence-aware + Q&A structure preserved | 199,752 | 33.4 | ~12 min |
| **V3** | Semantic similarity (BGE-small per-sentence, cosine threshold 0.55) | 214,370 | 30.8 | ~95 min |

Code blocks remain atomic across all variants. SHA1-based deduplication removes 3–5% per variant. V2 is the workhorse variant for downstream evaluation.

The HTML splitter is hand-written using only `html.parser`; it injects a `[CODE_BLOCK]` sentinel into prose where code was extracted, preserving positional context.

### `NB-02` — Build Graph

Builds a typed knowledge graph for each chunk variant:

**Nodes:** chunks + Python entities (function names, class names, dotted identifiers, exception classes).

**Edge types:**
- `MENTIONS` (chunk → entity), weighted by TF
- `CO_OCCURS_WITH` (entity ↔ entity), weighted by co-occurrence count
- `ANSWERS` (answer_prose chunk → question chunk), structural
- `CONTAINS_CODE` (parent chunk → code chunk), structural

**Entity extraction** uses `ast.parse` on code chunks (with regex fallback for partial code) and a regex-based extractor on prose. An **AMBIGUOUS_LIBS guard** filters identifiers that are also common English words (`time`, `string`, `re`) unless they appear in code-import contexts. A **GENERIC_DEFS list** strips boilerplate names (`__init__`, `main`, `self`).

Without these guards, `entity:time` alone would connect 11,000+ chunks. With them, it connects ~800 — almost all genuinely about the `time` module.

**V2 graph stats:** 205,542 nodes (199,752 chunks + 5,790 entities), 402,893 edges total, 152,288 MENTIONS edges.

### `NB-03` — Indexing

Builds two retrieval indices per chunk variant:

**1. BM25 inverted index** with hand-rolled tokenizer:
- Regex pattern preserves dotted identifiers (`pandas.merge` → one token + sub-parts `pandas`, `merge`)
- camelCase / underscore splitting for sub-tokens
- Stop-word filtering + lowercasing
- `[CODE_BLOCK]` sentinel stripped before indexing

The compact storage format flattens the Python dict-of-lists into four NumPy arrays (`postings_chunk_ids` int32, `postings_tf` int16, `term_offsets` int32, `idf` float32) + a `term_to_index` dict. Memory-mapped at load time. **5× smaller** and **~8× faster to load** than pickle.

| Variant | Unique terms | Total postings | avgdl |
|---|---|---|---|
| V1 | 225,521 | 5,385,885 | 43.7 |
| V2 | 196,385 | 4,350,281 | 33.4 |
| V3 | 195,629 | 4,328,195 | 30.8 |

**2. Dense embeddings** via BGE-small over all chunks, length-sorted batching for ~2× throughput, L2-normalized (so cosine = dot product = single matmul at query time). Total embedding matrix: ~293 MB per variant (199,752 × 384 × float32 for V2).

At 200K chunks, exact matmul is fast enough (~30 ms) that no ANN library (FAISS, HNSW) is needed.

### `NB-04` — The Query Pipeline

The 11-stage end-to-end pipeline with full evaluation. Key components:

**RRF (Reciprocal Rank Fusion)** for combining BM25 top-30 and dense top-30:
```
RRF(c) = Σ_r  1 / (k + rank_r(c))     with k = 60
```

**Graph expansion** in two strategies running in parallel:
- **Structural** (ANSWERS + CONTAINS_CODE edges, hop penalty 0.6) — high-precision local expansion
- **Entity-hub** (MENTIONS → reverse-MENTIONS, hop penalty 0.3, `HUB_MAX_DEGREE = 500` filter) — lateral discovery

**Cross-encoder rerank** of seeds + expansions (~40 candidates), with `+0.3` boost for accepted answers.

**Refusal gate**: if top-1 CE score < `CE_REFUSAL_THRESHOLD = 2.0`, skip generation and return a fixed refusal message. Threshold chosen empirically — legitimate queries score 4.83–8.74, off-topic queries score below 0.9.

**Generation** with Qwen2.5-1.5B-Instruct at fp16 (~3.1 GB VRAM, ~24 tok/s on T4). Greedy decoding, `max_new_tokens=400`, system prompt constrains the model to cite sources and refuse when sources don't answer.

**Citation tracking** via tolerant regex (`[Source N]`, `(Source N)`, `Source N` all match) → maps source numbers back to chunk_ids → records (source_num, chunk_id, doc_type, is_accepted, ce_score) tuples.

---

## Key Design Decisions

These are the choices that materially shaped the project. The 60–70 page documentation goes into each in depth; this is the elevator version.

### 1. Three chunking variants in parallel, not one tuned strategy

Running V1 / V2 / V3 costs ~2 hours upfront but makes all downstream decisions comparable. Switching variants in NB-04 is one line of code. Without parallel variants, every chunking choice becomes a guess.

### 2. Hand-rolled code-aware tokenizer

NLTK / spaCy tokenize `pandas.merge` as `["pandas", ".", "merge"]` and drop the dot. For Python documentation that's a serious loss. Our tokenizer emits `pandas.merge` as one token **and** its sub-parts (`pandas`, `merge`) so both exact and partial matches work.

### 3. Compact NumPy storage for BM25

Pickled Python dict: 150 MB, 25 s load. NumPy arrays (memory-mapped): 30 MB, 3 s load. Same correctness, 8× faster, 5× smaller. This wasn't a "nice-to-have" — it changed the developer experience from slow-iteration to fast-iteration.

### 4. Hand-coded RRF instead of score normalization

BM25 (range 0–30) and cosine (range −1 to 1) don't combine well on raw scores. RRF discards scores and fuses on ranks alone:
```python
rrf = sum(1.0 / (60 + r) for r in ranks_of_chunk_across_rankers)
```
Five lines. Robust to ranker idiosyncrasies. Industry standard.

### 5. AST-based entity extraction with explicit ambiguity guard

Python's `ast.parse` gives us authoritative identifiers from code chunks. The `AMBIGUOUS_LIBS` filter prevents English words from becoming graph hubs. The `HUB_MAX_DEGREE = 500` filter at query time prevents even legitimate hubs from flooding expansion with noise.

### 6. Cross-encoder confidence as the refusal signal

Asking Qwen-1.5B to refuse off-topic queries via prompt instructions failed (the 1.5B model is too small to reliably follow that instruction — it confidently answered "what is the capital of France" with a fabricated citation). The cross-encoder, by contrast, is **trained** to score query-document relevance. Its top-1 score is a far better refusal signal than any prompt-level intervention.

The gap between legitimate and off-topic queries in our evaluation:
- Legitimate: CE ∈ [4.83, 8.74]
- Off-topic: CE ∈ [−7.47, 0.87]

Threshold of 2.0 sits in the clean gap. Refusal correctness rose from 80% (no gate) to 90% (with gate).

### 7. One-directional graph storage + in-memory reverse index

Storing both directions of MENTIONS edges doubles disk usage. Storing only the forward direction means NB-04 has to build a reverse index at load time — but that takes <1 second and uses ~50 MB of RAM. Right trade-off for our scale.

---

## Evaluation

### Automated metrics (CE-judged, 10 queries, V2)

| Metric | Value |
|---|---|
| Precision@5 | 0.520 |
| Precision@8 | 0.487 |
| Recall@5 | 0.267 |
| Recall@8 | 0.375 |
| F1@8 | 0.424 |
| MRR | 0.800 |
| Hit@8 | 0.800 |
| nDCG@8 | 0.490 |

### Generation metrics

| Metric | Value |
|---|---|
| Answers with citation | 8/8 (100%) |
| Mean citations per answer | 2.25 |
| Citation accuracy | 0.778 |
| Accepted-source rate | 0.278 |

### Manual rubric (3 axes × 10 queries, 2 points each)

| Axis | Mean | N |
|---|---|---|
| A: Retrieval (do top chunks answer the question?) | 1.75 / 2.0 | 8 answered |
| B: Faithfulness (does answer match sources?) | 1.62 / 2.0 | 8 answered |
| C: Response Quality (is answer useful?) | 1.70 / 2.0 | 10 (incl. refusals) |

**Composite: 44 / 52 = 84.6%**

### Honest caveat: weak supervision

The automated metrics use the **cross-encoder as the relevance judge** (chunks with CE > 2.0 count as relevant). This is the same cross-encoder doing the reranking — so it's judging itself. The numbers are therefore upper bounds, not ground truth. Real evaluation would need human-labeled relevance judgments (cost: 60–120 minutes of careful reading for these 10 queries; we did not produce them).

The manual rubric is honest human grading and is the more trustworthy signal.

---

## Known Limitations

These are documented in detail in the project documentation. Briefly:

1. **Subjective questions slip through the refusal gate.** "What is the best programming language?" scored CE = 5.74 (above threshold) because the corpus contains many opinion chunks. The system answered when it should have refused. A subjectivity classifier would help.

2. **Small-model drift on long contexts.** Qwen-1.5B given 8 source chunks sometimes tries to address every source, drifting into chunks the user didn't ask about. A 7B+ model would handle this gracefully; on free Kaggle that's not an option.

3. **Confabulated execution output.** Qwen sometimes invents plausible-looking print outputs from training memory rather than the sources. We have no fix within budget; would need an execution-and-verification step.

4. **Modest graph contribution (10.9%).** On queries where hybrid retrieval is already strong, the graph contributes little. It would shine on harder multi-hop queries that aren't in our 10-query eval.

5. **Single corpus.** Real multi-corpus GraphRAG (linking entities across heterogeneous document collections) is not implemented here.

6. **CE-as-judge bias.** Already noted above. Treat retrieval metrics as upper bounds.

---

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| Compute | Kaggle Free Tier (Tesla T4) | $0 cost, reproducible by anyone |
| Embedding model | BGE-small-en-v1.5 (33M params, 384-dim) | Strong MTEB performance, small enough to ship in a Kaggle dataset |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Industry standard for MS MARCO reranking, 80 MB |
| Generator LLM | Qwen2.5-1.5B-Instruct (fp16) | Best instruction-following at 1.5B; fits in T4 VRAM with everything else loaded |
| Vector index | NumPy matmul (no FAISS) | At 200K chunks, exact search beats approximate; only adopt ANN at ~10M chunks |
| Sparse index | Hand-rolled BM25 with compact NumPy postings | Pedagogical clarity + 8× faster load than pickle |
| Graph | Pickled adjacency dict (no NetworkX) | We only need 1-hop lookups; NetworkX carries unused machinery |
| HTML splitter | `html.parser` (stdlib only) | No BeautifulSoup dependency; fast on bounded SO HTML |
| Entity extraction | `ast.parse` + regex fallback | Authoritative for valid Python, graceful for partials |

**No** `rank_bm25`, FAISS, NetworkX, LangChain, or LlamaIndex were used. Every retrieval algorithm is hand-implemented.

---

## Citing / Reproducing

If you use this project, please attribute it as:

```
Tanmay (2025). GraphRAG From Scratch: A Hand-Built Hybrid Retrieval-Augmented
Generation Pipeline over the StackOverflow Python Corpus.
GitHub: https://github.com/yourusername/graphrag-from-scratch
Kaggle: https://www.kaggle.com/tanmay0483
```

This project builds on:
- BAAI BGE-small-en-v1.5 ([paper](https://arxiv.org/abs/2309.07597), [model](https://huggingface.co/BAAI/bge-small-en-v1.5))
- Microsoft cross-encoder/ms-marco-MiniLM-L-6-v2 ([model](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2))
- Alibaba Qwen2.5-1.5B-Instruct ([model](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct))
- Robertson & Sparck Jones' BM25 (1994)
- Cormack et al.'s Reciprocal Rank Fusion (2009)
- Edge et al.'s GraphRAG paper ([arXiv:2404.16130](https://arxiv.org/abs/2404.16130), 2024)
- StackSample Python dataset on Kaggle ([dataset](https://www.kaggle.com/datasets/stackoverflow/pythonquestions))

---

## License

MIT License. See [LICENSE](LICENSE) for details.

The published Kaggle datasets are licensed under the same terms. The underlying StackOverflow content is CC BY-SA 4.0; the chunks dataset preserves this attribution.

---

## Links

- 🔗 **GitHub:** [yourusername/graphrag-from-scratch](https://github.com/yourusername/graphrag-from-scratch)
- 📊 **Kaggle Profile:** [tanmay0483](https://www.kaggle.com/tanmay0483)
- 📦 **Datasets:**
  - [graphrag-models](https://www.kaggle.com/datasets/tanmay0483/graphrag-models)
  - [graphrag-chunks](https://www.kaggle.com/datasets/tanmay0483/graphrag-chunks)
  - [graphrag-graph](https://www.kaggle.com/datasets/tanmay0483/graphrag-graph)
  - [graphrag-indices](https://www.kaggle.com/datasets/tanmay0483/graphrag-indices)

---

<p align="center">
  <i>Built end-to-end on free-tier Kaggle. Every algorithm hand-implemented. Every number measured.</i>
</p>

# Notebooks

These are the five Kaggle notebooks that produce and consume the four published Kaggle datasets. They are designed to run on Kaggle's free-tier GPU (Tesla T4) with the corresponding datasets attached, not on a local machine without those datasets.

## Pipeline

| # | Notebook | Reads | Writes | Time |
|---|---|---|---|---|
| **NB-00** | `graphrag-nb-00-setup.ipynb` | (internet, one-time) | [`tanmay0483/graphrag-models`](https://www.kaggle.com/datasets/tanmay0483/graphrag-models) | ~2 min |
| **NB-01** | `graphrag-nb-01-ingest-chunk.ipynb` | StackSample Python, `graphrag-models` | [`tanmay0483/graphrag-chunks`](https://www.kaggle.com/datasets/tanmay0483/graphrag-chunks) | ~95 min (V3 dominates) |
| **NB-02** | `graphrag-nb-02-build-graph.ipynb` | `graphrag-chunks` | [`tanmay0483/graphrag-graph`](https://www.kaggle.com/datasets/tanmay0483/graphrag-graph) | ~12 min |
| **NB-03** | `graphrag-nb-03-index.ipynb` | `graphrag-chunks`, `graphrag-models` | [`tanmay0483/graphrag-indices`](https://www.kaggle.com/datasets/tanmay0483/graphrag-indices) | ~25 min |
| **NB-04** | `graphrag-nb-04-query.ipynb` | All four datasets above + Qwen2.5-1.5B | (in-notebook results, no published dataset) | seconds per query |

## How to run on Kaggle

1. Sign up at [kaggle.com](https://www.kaggle.com/) (free).
2. Click **New Notebook**, then **File → Upload Notebook** and pick the `.ipynb` you want to run.
3. In the right sidebar:
   - **+ Add Input** → search for and attach the dataset(s) listed in the table above.
   - **Settings → Accelerator** → choose `GPU T4 x2` (free tier).
   - **Settings → Internet** → turn OFF (NB-01 through NB-04 don't need internet; NB-00 is the only one that downloads models).
4. **Run All**.

> **Quickest path**: just run NB-04 with all four datasets attached. It loads the pre-built indices and graph and is ready to query in ~30 seconds.

## What each notebook does

### NB-00 — Model setup

Downloads two models from Hugging Face, validates them, writes a tiny manifest, and saves them to `/kaggle/working` for publishing as the `graphrag-models` dataset.

- BGE-small-en-v1.5 (33 M params, 384-dim) — used for dense retrieval and V3 semantic chunking.
- cross-encoder/ms-marco-MiniLM-L-6-v2 (80 MB) — used for reranking and the refusal gate.

After running, click **Save Version → Quick Save → Output**, then go to your output → **New Dataset** to publish.

### NB-01 — Ingest and chunk

Reads the StackSample CSVs, narrows to the top 30 K Python questions by score plus all attached answers (58,435 rows), runs the HTML splitter, and produces three parallel chunk variants:

- **V1 fixed** — 600-char sliding window, 100-char overlap, 187,355 chunks
- **V2 sentence** — sentence-aware + Q&A structure preserved, 199,752 chunks **(workhorse)**
- **V3 semantic** — embedding-similarity boundaries via BGE-small, 214,370 chunks

All three are deduplicated by SHA1 and saved as Parquet.

### NB-02 — Build graph

For each chunk variant, extracts Python entities (via `ast.parse` for code; regex with ambiguity guards for prose) and builds an in-memory knowledge graph with four typed edges:

- `MENTIONS` (chunk → entity)
- `CO_OCCURS_WITH` (entity ↔ entity)
- `ANSWERS` (answer_chunk → question_chunk)
- `CONTAINS_CODE` (parent_chunk → code_chunk)

Saves three pickled graphs. V2 graph has 205,542 nodes and 402,893 edges with 5,790 entities.

### NB-03 — Index

For each chunk variant, builds two retrieval indices:

- **BM25 inverted index** with our hand-rolled code-aware tokenizer, flattened into a compact NumPy format (memory-mappable, 5× smaller than pickle, ~8× faster to load).
- **Dense embeddings** via BGE-small over all chunks, length-sorted batching, L2-normalized.

Six total artifacts (3 BM25 + 3 dense). The compact-format roundtrip is verified to produce bit-identical scores to the Python-dict version.

### NB-04 — Query pipeline

The full GraphRAG query loop end-to-end. Eleven stages from tokenization to citation extraction. Includes:

- BM25 + dense + RRF fusion (top-20 seeds)
- Multi-strategy graph expansion (structural + entity-hub) using a reverse-MENTIONS index built at load time
- Cross-encoder reranking with `+0.3` boost for accepted answers
- **Refusal gate** at `CE_REFUSAL_THRESHOLD = 2.0` — skips generation when no chunks are confidently relevant
- Qwen2.5-1.5B-Instruct generation at fp16 (~24 tok/s on T4)
- Tolerant citation regex matching `[Source N]`, `(Source N)`, and bare `Source N`

Finishes with a full 10-query evaluation: Precision@K, Recall@K, MRR, Hit@K, nDCG@8, citation accuracy, refusal correctness, latency P50/P95, plus a manual 3-axis rubric.

## What if I want to use the algorithms outside Kaggle?

Use the `src/graphrag/` Python package. It has the same algorithms factored into importable modules with tests. See the top-level README's "Repository Structure" section.

The notebooks remain the canonical end-to-end demonstration on Kaggle hardware; the package is the reusable distillation.

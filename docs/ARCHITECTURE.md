# Architecture Deep Dive

This document explains the architectural choices behind GraphRAG From Scratch in more depth than the [README](../README.md). For the full 60-page theoretical writeup, see the Word document produced from the notebooks.

## Contents

1. [Why hybrid retrieval beats either alone](#why-hybrid-retrieval-beats-either-alone)
2. [The three-chunking-variants decision](#the-three-chunking-variants-decision)
3. [Why hand-roll BM25 and the tokenizer](#why-hand-roll-bm25-and-the-tokenizer)
4. [The compact BM25 storage format](#the-compact-bm25-storage-format)
5. [The knowledge graph: edge types and hub control](#the-knowledge-graph-edge-types-and-hub-control)
6. [Reciprocal Rank Fusion vs score normalization](#reciprocal-rank-fusion-vs-score-normalization)
7. [Graph expansion: two strategies, hop penalties, hub filter](#graph-expansion-two-strategies-hop-penalties-hub-filter)
8. [The refusal gate](#the-refusal-gate)
9. [Why Qwen2.5-1.5B specifically](#why-qwen25-15b-specifically)
10. [Evaluation methodology](#evaluation-methodology)
11. [What we deliberately don't do](#what-we-deliberately-dont-do)

---

## Why hybrid retrieval beats either alone

BM25 and dense retrieval fail in different ways, and the failures are largely uncorrelated. This is the empirical justification for combining them.

**BM25 fails at paraphrase.** A query asking about "combining dataframes" misses chunks that say "merging tables" because the query terms don't appear in those chunks. BM25 is a bag-of-words model; it can only reward overlap, not semantic similarity.

**Dense retrieval fails at exact identifier match.** A query for `subprocess.Popen` may not retrieve chunks containing `subprocess.Popen` if the embedding space happens to cluster Popen with other process-spawning concepts. Dense retrieval excels at synonyms and paraphrases but can lose precision on rare technical terms.

On our running test query "how to merge two pandas dataframes", BM25 top-5 and dense top-5 overlapped in **only one chunk**. The other nine were different views of the same query.

This empirical disjointness is what makes fusion worthwhile. If both retrievers always agreed, fusion would be wasted compute.

## The three-chunking-variants decision

We built V1 (fixed window), V2 (sentence-aware), and V3 (semantic similarity) in parallel rather than picking one. Running three variants costs ~2 hours of compute upfront but makes every downstream comparison apples-to-apples.

The alternative — pick one strategy and hope — turns every chunking choice into a guess that can't be checked against an alternative. With three variants available, NB-04 can swap variants in one line of code and re-run evaluation.

V2 became the workhorse for reported metrics. We did not run a full V1 vs V2 vs V3 comparison in the final evaluation — budget ran out — but the infrastructure exists.

## Why hand-roll BM25 and the tokenizer

Off-the-shelf BM25 libraries (`rank_bm25`, Whoosh, Elasticsearch) all use general-purpose tokenizers that destroy dotted Python identifiers. `pandas.merge` gets split into `["pandas", ".", "merge"]` and the dotted form is lost — but the dotted form is exactly what queries about specific library APIs want to match.

Our [tokenizer](../src/graphrag/tokenizer.py) emits dotted identifiers AS A WHOLE TOKEN *and* its sub-parts. So `pandas.merge` produces `["pandas.merge", "pandas", "merge"]`. A query for `merge` still matches chunks containing `pandas.merge` (via the sub-part), while a query for `pandas.merge` hits the precise form (via the whole-token match).

Plus a hand-rolled BM25 is ~150 lines of code that runs in vanilla NumPy. The pedagogical value of seeing the actual formula compute is high, and there's no library overhead or surprise behavior to debug.

## The compact BM25 storage format

A pickled Python `dict[term, list[(chunk_id, tf)]]` is the obvious representation but is slow to load (~25 s for 4.3 M postings) and ~150 MB on disk.

We [flatten it to NumPy arrays](../src/graphrag/indexing/bm25_compact.py):

| Array | Dtype | Size for V2 | Purpose |
|---|---|---|---|
| `postings_chunk_ids` | int32 | ~17 MB | chunk IDs concatenated across all terms |
| `postings_tf` | int16 | ~9 MB | term frequencies, parallel to above |
| `term_offsets` | int32 | ~0.8 MB | where each term's postings start |
| `idf` | float32 | ~0.8 MB | precomputed IDF per term |
| `doc_lengths` | int32 | ~0.8 MB | length per chunk, indexed by chunk_id |
| `term_to_index` | pickle dict | ~3 MB | term string → row in the arrays |

Total: ~31 MB on disk, ~3 s load with memory mapping. **5× smaller, ~8× faster** than pickle, bitwise identical retrieval.

The `int16` TF cap of 32,767 is far above our observed max of ~600. The `int32` chunk_id cap of ~2 billion is far above our 200K chunks. Both choices are safe.

## The knowledge graph: edge types and hub control

The graph has four edge types, each capturing a relationship that lexical/semantic retrieval can't:

| Edge | Source → Target | Weight | What it captures |
|---|---|---|---|
| `MENTIONS` | chunk → entity | TF of entity in chunk | "this chunk is about this identifier" |
| `CO_OCCURS_WITH` | entity ↔ entity | # chunks containing both | corpus-level concept association |
| `ANSWERS` | answer_chunk → question_chunk | 1.0 | Q&A structure |
| `CONTAINS_CODE` | parent_chunk → code_chunk | 1.0 | intra-document structure |

The CO_OCCURS_WITH edge is what enables true multi-hop reasoning. From `entity:pandas.merge` we can walk via CO_OCCURS_WITH to `entity:pandas.concat` because many chunks discuss both — capturing a relationship that lives nowhere in any single chunk.

**The hub problem.** Some entities are too connected to be useful. `entity:numpy` is mentioned in ~7K chunks; a walk through it can land anywhere. We control hubs with two filters:

1. **At graph construction**: the [ambiguity guard](../src/graphrag/graph/vocabularies.py) blocks common English words (`time`, `string`, `re`, `http`) from becoming entities unless they appear in code-import contexts. Without this guard, `entity:time` alone would connect 11,000+ chunks (most about durations, not the module). With it, ~800 chunks (most genuinely about `time` the module).

2. **At query time**: `HUB_MAX_DEGREE = 500` in [graph_expansion.py](../src/graphrag/query/graph_expansion.py) — graph walks skip entities connected to more than 500 chunks. Even legitimate hubs like `numpy` are skipped because they'd flood the candidate pool with noise.

## Reciprocal Rank Fusion vs score normalization

BM25 scores typically range 0–30, unbounded above. Cosine similarity ranges −1 to 1, tightly bounded. Averaging them lets BM25 dominate by magnitude. Normalizing both is fragile — the optimal normalization is query-dependent.

[RRF](../src/graphrag/query/rrf.py) sidesteps the whole problem by ignoring score magnitudes and using only ranks:

```
RRF(c) = Σ_r  1 / (k + rank_r(c))     with k = 60
```

A chunk at rank 1 in BM25 and rank 7 in dense gets `1/(60+1) + 1/(60+7) ≈ 0.031`. A chunk in only one list gets one contribution. A chunk in neither contributes 0.

Properties:
- **Scale-free** — works on any pair of rankers.
- **Diversifying** — chunks ranked well in both rankers can beat chunks ranked #1 in one and #100+ in the other.
- **Single hyperparameter** — `k = 60` from the original 2009 Cormack paper.
- **5 lines of code.**

This is the standard hybrid-fusion method in production search systems (Elasticsearch, Vespa, Weaviate, OpenSearch).

## Graph expansion: two strategies, hop penalties, hub filter

After RRF produces 20 seeds, [graph_expand](../src/graphrag/query/graph_expansion.py) walks the graph to discover related chunks.

**Strategy A: structural** (`hop_penalty = 0.6`)
```
seed_chunk -- ANSWERS|CONTAINS_CODE --> related_chunk
```
By construction, structural neighbors are tightly related to the seed (same Q&A pair). High precision, capped at 2 per seed.

**Strategy B: entity hub** (`hop_penalty = 0.3`)
```
seed_chunk -- MENTIONS --> entity -- MENTIONED_BY --> other_chunk
```
The "find chunks via shared entities" pattern — the actual GraphRAG payoff. Skips entities with > `HUB_MAX_DEGREE` connections. Capped at 2 per seed.

**Honest observation: graph contribution is 10.9%** on our 10 evaluation queries. The cross-encoder reranker that comes next doesn't care where candidates came from; it picks the most relevant chunks regardless. On queries where hybrid retrieval already finds strong seeds, the graph adds little. On queries where seeds are weak, the graph can rescue retrieval. We documented this honestly rather than overselling the architecture.

## The refusal gate

Our initial pipeline had a clear failure mode. Asking "what is the capital of France" — a question our corpus doesn't answer — produced a confident "According to Source 4, the capital of France is Paris" citing a chunk that did not mention Paris. Qwen-1.5B drew on its parametric memory and fabricated a citation.

This is the worst kind of RAG failure: confident, cited, completely wrong. Prompt-level instructions to refuse didn't work — Qwen-1.5B is too small to reliably follow that instruction.

The fix: [the refusal gate](../src/graphrag/query/pipeline.py) runs after cross-encoder rerank but before generation. If `top_1_ce_score < 2.0`, we skip generation and return a fixed refusal message.

Why CE confidence is the right signal: the cross-encoder is *trained specifically* to score query-document relevance. The bi-encoder isn't (it's trained for embedding similarity). Qwen-1.5B is trained to follow instructions, which it does poorly at this size.

After observing the score distribution:
- Legitimate queries: CE ∈ [4.83, 8.74]
- Off-topic queries: CE ∈ [−7.47, 0.87]

The threshold of 2.0 sits in the clean gap. Refusal correctness on our 10-query eval rose from 80% (no gate) to 90% (with gate).

## Why Qwen2.5-1.5B specifically

Constraints:
- Must fit in Tesla T4 VRAM (14.6 GB) alongside BGE + cross-encoder + embedding matrix (already ~5 GB).
- Must support fp16 reliably (T4 is sm_75 — supports fp16 natively, but P100 is sm_60 with buggy fp16).
- Must follow instructions well enough to cite sources.

Qwen2.5-1.5B at fp16 uses ~3.1 GB VRAM and generates at ~24 tok/s on T4. The 1.5B size is small enough to be free in compute terms and big enough to produce coherent answers most of the time.

The 7B variant would handle long-context drift better but doesn't fit in our memory budget on free Kaggle.

## Evaluation methodology

We report two layers:

1. **CE-judged automated metrics** (Precision@K, Recall@K, MRR, nDCG, Hit@K). The cross-encoder is the relevance judge: chunks with `CE > 2.0` count as relevant. These are upper bounds — the same model that ranks chunks is judging itself, so there's optimistic bias.

2. **Manual rubric** (10 queries × 3 axes × 2 points). Axes: Retrieval (did the top chunks answer the question?), Faithfulness (does the answer match the sources?), Response Quality (is the answer useful?). Composite: 44 / 52 = 84.6%.

The manual rubric is the more trustworthy signal because it's actual human grading.

Real evaluation would use human-labeled relevance judgments à la BEIR or MS MARCO — for each query, a person reads candidates and marks relevant. We did not produce these because the cost (~60–120 minutes of careful reading) exceeded the project budget. The CE-judged numbers are honestly labeled as such throughout the documentation.

## What we deliberately don't do

- **No FAISS or HNSW**: at 200K chunks × 384-dim, exact matmul is ~30 ms. Approximate-NN libraries pay off above ~10M chunks.
- **No NetworkX**: we only need 1-hop adjacency lookup and edge-type filtering. A `dict[node_id, dict[node_id, edge_data]]` does both with no overhead and loads ~5× faster than reconstructing a NetworkX graph from pickle.
- **No LangChain, LlamaIndex, or other RAG frameworks**: the point is to show the algorithms, not to glue together opaque library calls.
- **No fine-tuning**: BGE, cross-encoder, and Qwen are all used zero-shot. All wins come from retrieval quality, not from teaching the models about our corpus.
- **No streaming, no session memory, no multi-turn**: production features that distract from the architectural ideas. The `ask()` function is one-shot by design.
- **No LLM-based entity extraction**: the Microsoft GraphRAG paper uses an LLM to extract entities and build summaries. We use `ast.parse` + curated vocabulary lists. Cost: zero per chunk (vs LLM API costs that would dwarf the rest of the project). Trade-off: our entity coverage is narrower than an LLM extractor would produce.

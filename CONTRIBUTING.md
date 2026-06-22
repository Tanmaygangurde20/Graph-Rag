# Contributing

Thanks for your interest in GraphRAG From Scratch. This is a personal project but contributions are welcome.

## Quick orientation

The project has a **dual structure**:

  * **`notebooks/`** — the five Kaggle notebooks. These are the canonical end-to-end pipeline that runs on free-tier Kaggle GPUs.
  * **`src/graphrag/`** — the same algorithms factored into importable Python modules, with unit tests under `tests/`.

If you want to **change algorithm behavior**, change the source in `src/graphrag/`, update tests, and ideally also update the corresponding notebook cell so the two stay in sync.

If you want to **change the published Kaggle datasets** (chunks/graph/indices), you'll need to re-run the notebook(s) that produce them and republish.

## Setting up a local dev environment

```bash
git clone https://github.com/yourusername/graphrag-from-scratch.git
cd graphrag-from-scratch
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the tests:

```bash
pytest -v
```

The test suite runs WITHOUT torch/transformers — only `numpy`, `pandas`, and `pytest` are needed. The heavier dependencies (torch, sentence-transformers, transformers) are only required if you actually want to invoke models, which happens in the notebooks and `scripts/demo_query.py` but not in the algorithmic tests.

## Code style

  * **Black** for formatting (`black src/ tests/`).
  * **Ruff** for linting (`ruff check src/ tests/`).
  * **Type hints** on all public functions (use `from __future__ import annotations` to keep them as strings on Python 3.10).
  * **Docstrings** on all public functions — explain WHY, not just WHAT.
  * **Line length 100** (configured in `pyproject.toml`).

CI checks both on every PR.

## Things to keep in mind

### Tokenizer parity

The BM25 tokenizer used at INDEX-BUILD time must be byte-identical to the one used at QUERY time, or the index returns wrong results silently. If you change `tokenize()` in `src/graphrag/tokenizer.py`, you must also rebuild any persisted BM25 indices.

### The compact format is not just an optimization

The `bm25_compact.py` module isn't merely a storage detail — it's how the published `graphrag-indices` Kaggle dataset is laid out. If you change the array dtypes or file names, you break the dataset format.

### Graph storage is one-directional

The pickled graphs only have forward `MENTIONS` edges (chunk → entity). The reverse `entity → chunks` index is built in memory at load time via `build_reverse_mentions_index`. If you change this, NB-04's graph expansion stage will break.

### Tests should be fast

Keep individual tests under a second. The tests should be runnable in <10 s total on CI; that's the point of factoring out the algorithmic code from the model-heavy notebooks.

### Honesty about limitations

The README and architecture doc include sections on limitations and known failure modes. New contributions should preserve this — don't oversell capabilities the system doesn't have. If you fix a known failure mode (subjective question refusal, long-context drift, etc.), update the relevant section.

## What's out of scope

  * **Switching the embedding model.** BGE-small is the choice for fitting in free-tier Kaggle VRAM. A PR switching to a 7B-parameter embedder won't run on Kaggle's free GPU.
  * **Adding LangChain / LlamaIndex / framework wrappers.** The point of this project is to show the algorithms; framework dependencies obscure them.
  * **Production features** like streaming, session memory, multi-turn refinement. They're worthwhile but each is a project of its own.

## Reporting bugs

Open an issue with:

  * What you ran (notebook cell or `scripts/demo_query.py` invocation)
  * What you expected
  * What you got (error message, unexpected output, etc.)
  * Your environment (Python version, OS — for notebooks, the Kaggle accelerator type)

If the bug only manifests on Kaggle, share a copy of the notebook with the failing cell and any stderr output.

## License

By contributing, you agree your contributions will be licensed under the [MIT License](LICENSE).

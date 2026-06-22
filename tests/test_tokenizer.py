"""Tests for the code-aware tokenizer.

Critical invariants we test:
  * Dotted identifiers like ``pandas.merge`` produce both the whole dotted
    form AND each sub-part.
  * The ``[CODE_BLOCK]`` sentinel is stripped before tokenization (so it
    doesn't pollute the index with phantom 'code'/'block' tokens).
  * camelCase and snake_case are split into sub-parts.
  * Stopwords are dropped.
"""

from graphrag.tokenizer import STOPWORDS, tokenize


class TestDottedIdentifiers:
    def test_dotted_is_kept_whole(self):
        tokens = tokenize("pandas.merge example")
        assert "pandas.merge" in tokens

    def test_dotted_emits_subparts(self):
        tokens = tokenize("pandas.merge example")
        assert "pandas" in tokens
        assert "merge" in tokens

    def test_deeply_dotted(self):
        tokens = tokenize("os.path.join('a', 'b')")
        assert "os.path.join" in tokens
        assert "os" in tokens
        assert "path" in tokens
        assert "join" in tokens

    def test_trailing_dot_stripped(self):
        # Sentence-ending period after an identifier should not break the token
        tokens = tokenize("Use pd.merge.")
        # Either 'pd.merge' (preferred) or 'merge' must be present, but never 'merge.'
        assert not any(t.endswith(".") for t in tokens)


class TestCaseSplitting:
    def test_camel_case_split(self):
        tokens = tokenize("getUserName")
        assert "get" in tokens
        assert "user" in tokens
        assert "name" in tokens

    def test_snake_case_split(self):
        tokens = tokenize("get_user_name")
        assert "get" in tokens
        assert "user" in tokens
        assert "name" in tokens

    def test_mixed_case(self):
        tokens = tokenize("getUserName and snake_case_helper")
        for expected in ("get", "user", "name", "snake", "case", "helper"):
            assert expected in tokens


class TestSentinelStripping:
    def test_code_block_sentinel_removed(self):
        tokens = tokenize("Use the [CODE_BLOCK] result.")
        # Sentinel must not leak as 'code' or 'block'
        assert "code" not in tokens
        assert "block" not in tokens
        # The other word 'result' should still be present (after stop-word filter)
        assert "result" in tokens

    def test_alternative_sentinel_forms(self):
        for sentinel in ("[CODE_BLOCK]", "[CODE]", "<<CODE>>"):
            tokens = tokenize(f"prefix {sentinel} suffix")
            assert "code" not in tokens
            assert "block" not in tokens


class TestStopwords:
    def test_common_stopwords_dropped(self):
        tokens = tokenize("the quick brown fox")
        assert "the" not in tokens
        # 'quick' and 'brown' should pass (not stopwords)
        assert "quick" in tokens
        assert "brown" in tokens

    def test_block_is_stopword(self):
        # Defense-in-depth: even if sentinel stripping fails, 'block' is a stopword
        assert "block" in STOPWORDS

    def test_question_words_dropped(self):
        tokens = tokenize("what is how to do")
        for q in ("what", "is", "how", "to", "do"):
            assert q not in tokens


class TestEdgeCases:
    def test_empty_string(self):
        assert tokenize("") == []

    def test_only_whitespace(self):
        assert tokenize("   \n\t  ") == []

    def test_only_punctuation(self):
        # No identifiers → empty
        assert tokenize("!!! ??? ...") == []

    def test_short_tokens_dropped(self):
        # Single-char identifiers are dropped (length < 2)
        tokens = tokenize("a b c x y z")
        assert tokens == []

    def test_duplicates_preserved(self):
        # TF computation depends on duplicates being kept
        tokens = tokenize("merge merge merge")
        assert tokens.count("merge") == 3


class TestRealisticInputs:
    """Spot checks on inputs the BM25 build/query path will see."""

    def test_pandas_query(self):
        tokens = tokenize("How do I merge two pandas DataFrames?")
        assert "merge" in tokens
        assert "pandas" in tokens
        # 'dataframes' camelCase-splits to 'data' + 'frames' but ALSO retains
        # the whole bare 'dataframes' token via _emit_parts. Either is fine
        # as long as 'pandas' and 'merge' are present.

    def test_import_statement(self):
        tokens = tokenize("import pandas as pd; df = pd.read_csv('file.csv')")
        assert "pandas" in tokens
        assert "pd.read_csv" in tokens
        assert "file.csv" in tokens

    def test_exception_context(self):
        tokens = tokenize("ValueError when converting string to int")
        # ValueError camelCase-splits to 'value' + 'error'
        assert "value" in tokens
        assert "error" in tokens

"""Tests for entity extraction from code and prose.

Covers the AST-based code path, the regex fallback for unparseable code,
and the AMBIGUOUS_LIBS guard that prevents English words like 'time' and
'string' from becoming graph hubs in noisy contexts.
"""

from graphrag.graph.entity_extraction import (
    extract_entities,
    extract_entities_from_code,
    extract_entities_from_prose,
)


class TestCodeExtractionAst:
    """The AST path — used when ast.parse() succeeds."""

    def test_simple_import(self):
        ents = extract_entities_from_code("import pandas")
        assert "pandas" in ents

    def test_import_as_alias(self):
        ents = extract_entities_from_code("import pandas as pd")
        # 'pd' alias should resolve to canonical 'pandas'
        assert "pandas" in ents

    def test_from_import(self):
        ents = extract_entities_from_code("from sklearn.model_selection import train_test_split")
        assert "sklearn" in ents
        assert "sklearn.model_selection" in ents

    def test_attribute_access_on_imported_lib(self):
        code = """
import pandas as pd
df = pd.read_csv('x.csv')
"""
        ents = extract_entities_from_code(code)
        assert "pandas.read_csv" in ents

    def test_function_def(self):
        ents = extract_entities_from_code("def my_helper(): pass")
        assert "def:my_helper" in ents

    def test_class_def(self):
        ents = extract_entities_from_code("class DataLoader: pass")
        assert "class:DataLoader" in ents

    def test_generic_init_filtered_by_dispatch(self):
        # extract_entities() applies the is_useful_def_or_class filter.
        # extract_entities_from_code() does NOT filter at the raw extraction step.
        raw = extract_entities_from_code("class Foo:\n    def __init__(self): pass")
        # Raw extraction includes the generics
        assert "def:__init__" in raw or "class:Foo" in raw  # at least one mention

        # But the dispatcher filters generics:
        filtered = extract_entities("class Foo:\n    def __init__(self): pass", "code")
        assert "def:__init__" not in filtered
        # class:Foo is also filtered out (Foo is in GENERIC_CLASSES)
        assert "class:Foo" not in filtered


class TestCodeExtractionRegexFallback:
    """Tests for the regex fallback used when ast.parse() fails."""

    def test_python2_print_falls_back(self):
        # Python 2 syntax — ast.parse() fails — should use regex fallback
        py2_code = 'print "hello"'
        ents = extract_entities_from_code(py2_code)
        # Regex fallback should not crash; may return empty Counter
        assert ents is not None  # at minimum, doesn't crash

    def test_ambiguous_libs_skipped_in_failing_code(self):
        # If code uses 'string' as a parameter name (NOT the module), the AST
        # fallback should NOT inject fake 'string' entity. See the bug
        # description in graph/entity_extraction.py.
        py2_code = """
class Foo:
    def from_string(cls, string):
        return cls._string_to_binary(string)
print "x"
"""
        ents = extract_entities_from_code(py2_code)
        # 'string' is in AMBIGUOUS_LIBS — bare mentions in failing-code fallback
        # should be skipped, NOT injected as a 'string' entity.
        assert "string" not in ents


class TestProseExtraction:
    def test_dotted_form_in_prose(self):
        ents = extract_entities_from_prose("Use pandas.merge to combine.")
        assert "pandas.merge" in ents
        assert "pandas" in ents

    def test_backtick_wrapped(self):
        ents = extract_entities_from_prose("The `pandas` library is useful.")
        assert "pandas" in ents

    def test_known_exception(self):
        ents = extract_entities_from_prose("You'll get a ValueError if it fails.")
        # Exceptions are prefixed with 'exc:'
        assert "exc:ValueError" in ents

    def test_ambiguous_lib_skipped_in_bare_prose(self):
        # 'time' is AMBIGUOUS_LIBS — bare prose mention should be ignored
        ents = extract_entities_from_prose("It runs in time linear to N.")
        assert "time" not in ents

    def test_ambiguous_lib_kept_after_import_hint(self):
        # 'import time' provides the CONTEXT_HINT 'import' before 'time'
        ents = extract_entities_from_prose("You can import time to measure duration.")
        assert "time" in ents


class TestDispatcher:
    def test_code_doc_type_routes_to_code_extractor(self):
        ents = extract_entities("import pandas", "code")
        assert "pandas" in ents

    def test_prose_doc_type_routes_to_prose_extractor(self):
        ents = extract_entities("Use pandas.merge for this.", "answer_prose")
        assert "pandas.merge" in ents

    def test_question_doc_type(self):
        ents = extract_entities("How do I use pandas.merge?", "question")
        assert "pandas.merge" in ents

    def test_mixed_doc_type_runs_both_extractors(self):
        # V1's 'mixed' chunks combine prose + code
        text = "I want to merge dataframes. import pandas as pd"
        ents = extract_entities(text, "mixed")
        assert "pandas" in ents

    def test_unknown_doc_type_returns_empty(self):
        ents = extract_entities("anything here", "unknown_type")
        assert dict(ents) == {}

    def test_empty_text(self):
        assert dict(extract_entities("", "code")) == {}
        assert dict(extract_entities("", "answer_prose")) == {}


class TestGenericsFiltered:
    def test_main_function_filtered(self):
        ents = extract_entities("def main(): pass", "code")
        assert "def:main" not in ents

    def test_dunder_methods_filtered(self):
        ents = extract_entities("class C:\n    def __init__(self): pass", "code")
        assert "def:__init__" not in ents

    def test_meta_class_filtered(self):
        ents = extract_entities("class Meta: pass", "code")
        assert "class:Meta" not in ents

"""Vocabulary constants used by entity extraction.

These lists are the single source of truth for what counts as a Python
identifier worth turning into a graph entity. They were built up empirically
during the project — every name on these lists is here because not having it
caused a specific noise problem in the resulting graph.

Why these are constants (not learned)
-------------------------------------
Entity extraction is the most fragile step in graph construction. Learned
extractors (NER models, LLM-based extraction) introduce variance run-to-run
and are expensive at corpus scale. Curated lists are boring, reproducible,
and cheap. The cost is manual maintenance when the corpus shifts.
"""

from __future__ import annotations

__all__ = [
    "KNOWN_LIBS",
    "ALIAS_TO_CANONICAL",
    "PYTHON_KEYWORDS",
    "KNOWN_EXCEPTIONS",
    "AMBIGUOUS_LIBS",
    "CONTEXT_HINTS_BEFORE",
    "GENERIC_DEFS",
    "GENERIC_CLASSES",
    "canonicalize",
    "is_useful_def_or_class",
]


KNOWN_LIBS: frozenset[str] = frozenset({
    # Standard library
    "os", "sys", "re", "json", "csv", "math", "random", "datetime", "time",
    "collections", "itertools", "functools", "io", "subprocess", "threading",
    "multiprocessing", "asyncio", "pathlib", "pickle", "copy", "string",
    "ast", "inspect", "typing", "argparse", "logging", "warnings", "traceback",
    "unittest", "abc", "enum", "dataclasses", "operator", "hashlib", "base64",
    "urllib", "http", "socket", "ssl", "email", "html", "xml", "sqlite3",
    "gzip", "zipfile", "tarfile", "tempfile", "shutil", "glob", "fnmatch",
    "struct", "binascii", "decimal", "fractions", "statistics", "queue",
    # Scientific Python
    "numpy", "pandas", "scipy", "sklearn", "matplotlib", "seaborn", "plotly",
    "statsmodels", "xgboost", "lightgbm", "catboost",
    # ML/DL frameworks
    "tensorflow", "torch", "keras", "transformers", "huggingface_hub",
    "sentence_transformers", "datasets", "accelerate", "peft", "trl",
    "langchain", "llama_index", "openai", "anthropic",
    # Web frameworks
    "flask", "django", "fastapi", "starlette", "uvicorn", "gunicorn",
    "requests", "urllib3", "httpx", "aiohttp", "websockets",
    # Web scraping / parsing
    "bs4", "beautifulsoup4", "lxml", "scrapy", "selenium", "playwright",
    # Image/CV
    "PIL", "cv2", "opencv-python", "scikit-image", "imageio",
    # Database / cache
    "sqlalchemy", "psycopg2", "pymongo", "redis", "elasticsearch",
    # Utilities
    "tqdm", "click", "rich", "pydantic", "attrs", "dotenv",
    "pyyaml", "toml", "configparser", "jinja2",
    # Testing
    "pytest", "mock", "hypothesis", "tox",
    # Async / distributed
    "celery", "kombu", "dask", "ray", "joblib",
    # Cloud / big data
    "boto3", "kafka", "pyspark", "airflow",
})


# Common aliases → canonical names. Used to fold ``np`` and ``numpy`` into
# the same graph entity. Without this, every chunk that does ``import numpy
# as np`` produces two entity hubs instead of one.
ALIAS_TO_CANONICAL: dict[str, str] = {
    "np": "numpy", "pd": "pandas", "plt": "matplotlib", "sns": "seaborn",
    "tf": "tensorflow", "sk": "sklearn", "BS": "bs4", "BeautifulSoup": "bs4",
    "beautifulsoup": "bs4", "beautifulsoup4": "bs4", "PIL": "PIL",
    "Image": "PIL", "cv": "cv2", "opencv": "cv2", "scikit-learn": "sklearn",
    "scikit-image": "skimage", "psycopg": "psycopg2",
    "huggingface": "huggingface_hub",
}


# Python keywords and builtins we never want as graph entities.
PYTHON_KEYWORDS: frozenset[str] = frozenset({
    "False", "None", "True", "and", "as", "assert", "async", "await",
    "break", "class", "continue", "def", "del", "elif", "else", "except",
    "finally", "for", "from", "global", "if", "import", "in", "is",
    "lambda", "nonlocal", "not", "or", "pass", "raise", "return", "try",
    "while", "with", "yield", "match", "case",
    "self", "cls", "print", "len", "range", "int", "str", "float", "bool",
    "list", "dict", "set", "tuple", "type", "id", "hash", "min", "max",
    "sum", "abs", "all", "any", "map", "filter", "zip", "enumerate",
    "open", "input", "iter", "next", "object", "super", "isinstance",
    "issubclass", "hasattr", "getattr", "setattr", "delattr", "vars",
    "dir", "help", "format", "repr",
})


# Built-in exceptions worth turning into ``exc:Foo`` entities. These are
# strong retrieval signals — a query about ``ValueError`` should find chunks
# discussing ``ValueError``.
KNOWN_EXCEPTIONS: frozenset[str] = frozenset({
    "ValueError", "TypeError", "KeyError", "IndexError", "AttributeError",
    "NameError", "RuntimeError", "OSError", "IOError", "FileNotFoundError",
    "PermissionError", "ZeroDivisionError", "StopIteration", "ImportError",
    "ModuleNotFoundError", "NotImplementedError", "RecursionError",
    "UnicodeError", "UnicodeDecodeError", "UnicodeEncodeError",
    "TimeoutError", "ConnectionError", "AssertionError",
})


# Library names that are ALSO common English words or common variable names.
# ``time``, ``string``, ``re``, ``http`` are valid library names but ``time``
# also appears in casual prose meaning "duration", and ``string`` is a common
# function parameter name. Bare mentions of these in prose are too noisy to
# turn into edges unless they appear in an import-like context.
AMBIGUOUS_LIBS: frozenset[str] = frozenset({
    "time", "string", "re", "http", "html", "os", "io", "copy", "random",
    "csv", "email", "socket", "queue", "traceback", "warnings", "logging",
    "math", "operator", "platform", "code", "types", "select", "signal",
    "weakref", "token", "test", "secrets", "uuid", "wave", "color",
    "configparser", "calendar", "array", "audio", "binascii",
    "requests", "mock", "input", "set",
})


# Words that, if they immediately precede an AMBIGUOUS_LIBS name in prose,
# count as evidence the name is being used in its library sense. E.g.,
# "import time" → time is the module, not a duration.
CONTEXT_HINTS_BEFORE: frozenset[str] = frozenset({
    "import", "imports", "imported", "importing", "from",
    "install", "installs", "installed", "installing", "pip", "conda",
    "module", "modules", "package", "packages", "library", "libraries",
    "require", "requires", "required",
})


# Function names so generic they add no signal as graph entities.
# Every class has ``__init__``; every script has ``main``; etc.
GENERIC_DEFS: frozenset[str] = frozenset({
    "__init__", "__str__", "__repr__", "__eq__", "__hash__", "__lt__",
    "__gt__", "__le__", "__ge__", "__ne__", "__call__", "__iter__",
    "__next__", "__len__", "__getitem__", "__setitem__", "__delitem__",
    "__contains__", "__enter__", "__exit__", "__new__", "__del__",
    "__bool__", "__int__", "__float__", "__add__", "__sub__", "__mul__",
    "__truediv__", "__floordiv__", "__mod__", "__pow__", "__and__",
    "__or__", "__xor__", "__lshift__", "__rshift__", "__neg__", "__pos__",
    "__abs__", "__invert__", "__format__", "__sizeof__", "__dir__",
    "__getattribute__", "__getattr__", "__setattr__", "__delattr__",
    "__init_subclass__", "__subclasshook__", "__reduce__", "__reduce_ex__",
    "__copy__", "__deepcopy__", "__getstate__", "__setstate__",
    "__class__", "__dict__", "__doc__", "__module__", "__name__",
    "main", "run", "test", "setup", "teardown", "init", "start", "stop",
    "process", "handle", "execute", "do", "get", "set", "update", "create",
    "delete", "remove", "add", "save", "load", "read", "write", "parse",
    "build", "make", "do_get", "do_post", "do_put", "do_delete",
    "setUp", "tearDown", "test_method",
})


# Class names so generic they add no signal.
GENERIC_CLASSES: frozenset[str] = frozenset({
    "Meta", "Config", "Settings", "Options", "Base", "BaseModel",
    "Manager", "Handler", "Wrapper", "Helper", "Utils", "Util",
    "MyClass", "MyModel", "Test", "TestCase", "Foo", "Bar", "Baz",
    "A", "B", "C", "X", "Y", "Z",
})


def canonicalize(name: str) -> str:
    """Map an identifier or alias to its canonical form.

    Examples
    --------
    >>> canonicalize("np")
    'numpy'
    >>> canonicalize("pandas")
    'pandas'
    """
    return ALIAS_TO_CANONICAL.get(name, name)


def is_useful_def_or_class(entity: str) -> bool:
    """Filter generic ``def:foo``/``class:Bar`` entities out of the graph.

    Returns False for entities like ``def:__init__`` or ``class:Meta`` that
    would otherwise become enormous hubs with no useful retrieval signal.
    Returns True for everything else (including non-def/class entities).
    """
    if entity.startswith("def:"):
        return entity[4:] not in GENERIC_DEFS
    if entity.startswith("class:"):
        return entity[6:] not in GENERIC_CLASSES
    return True

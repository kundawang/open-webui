"""Pytest configuration for backend retrieval tests.

The CI/container image used in this environment does not ship the heavy
langchain/rank_bm25 stacks.  The failure-distinguishing logic under test lives
in ``open_webui.retrieval.utils`` and only needs a handful of base classes from
those libraries, so we register lightweight stand-ins on ``sys.modules``
before the application package is imported.  Application code (vector DB
client, config, models) is imported for real.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

# Make ``backend/`` importable without installing the package.
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# A secret key is required at import time by open_webui.env.
os.environ.setdefault('WEBUI_SECRET_KEY', 'test-secret-key-for-retrieval-failure-tests')
# Slim mode skips the optional chromadb/sentence-transformers stacks that are
# not present in this environment; pgvector becomes the default vector backend.
os.environ.setdefault('USE_SLIM_DOCKER', 'true')
# Keep tests off any real database/network services.
os.environ.setdefault('ENABLE_OLLAMA_API', 'false')
os.environ.setdefault('ENABLE_OPENAI_API', 'false')


def _ensure_module(dotted_name: str) -> types.ModuleType:
    module = sys.modules.get(dotted_name)
    if module is None:
        module = types.ModuleType(dotted_name)
        sys.modules[dotted_name] = module
    return module


def _install_lightweight_stubs() -> None:  # noqa: C901 - test-only dependency shims, intentionally linear
    # --- langchain_core.document.Document ---------------------------------
    class Document:
        def __init__(self, page_content: str = '', metadata: dict | None = None, **kwargs):
            self.page_content = page_content
            self.metadata = dict(metadata or {})
            for key, value in kwargs.items():
                setattr(self, key, value)

    class BaseDocumentCompressor:
        pass

    class BaseLoader:
        pass

    class BaseRetriever:
        pass

    class CallbackManagerForRetrieverRun:  # pragma: no cover - structural stub
        pass

    # Callbacks is a type alias in the real library.
    Callbacks = object

    langchain_core = _ensure_module('langchain_core')
    langchain_core.__path__ = []  # mark as package so submodule imports work

    documents_pkg = _ensure_module('langchain_core.documents')
    documents_pkg.Document = Document
    documents_pkg.BaseDocumentCompressor = BaseDocumentCompressor
    langchain_core.documents = documents_pkg

    callbacks_pkg = _ensure_module('langchain_core.callbacks')
    callbacks_pkg.CallbackManagerForRetrieverRun = CallbackManagerForRetrieverRun
    callbacks_pkg.Callbacks = Callbacks
    langchain_core.callbacks = callbacks_pkg

    retrievers_pkg = _ensure_module('langchain_core.retrievers')
    retrievers_pkg.BaseRetriever = BaseRetriever
    langchain_core.retrievers = retrievers_pkg

    loaders_pkg = _ensure_module('langchain_core.document_loaders')
    loaders_pkg.BaseLoader = BaseLoader
    langchain_core.document_loaders = loaders_pkg

    # --- langchain_classic.retrievers -------------------------------------
    class ContextualCompressionRetriever:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    class EnsembleRetriever:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

    langchain_classic = _ensure_module('langchain_classic')
    langchain_classic.__path__ = []
    classic_retrievers = _ensure_module('langchain_classic.retrievers')
    classic_retrievers.ContextualCompressionRetriever = ContextualCompressionRetriever
    classic_retrievers.EnsembleRetriever = EnsembleRetriever
    langchain_classic.retrievers = classic_retrievers

    # --- rank_bm25.BM25Okapi ----------------------------------------------
    class BM25Okapi:
        def __init__(self, corpus=None, *args, **kwargs):
            self.corpus = corpus or []

    rank_bm25 = _ensure_module('rank_bm25')
    rank_bm25.BM25Okapi = BM25Okapi

    # --- validators (URL validation is irrelevant to these unit tests) ----
    class ValidationError(Exception):
        pass

    validators = _ensure_module('validators')
    validators.ValidationError = ValidationError

    def _url(_value: str, *args, **kwargs):
        return True

    validators.url = _url

    # --- PyYAML: provide load/dump as thin JSON-backed stand-ins ----------
    import json as _json

    yaml = _ensure_module('yaml')
    yaml.SafeLoader = type('SafeLoader', (), {})
    yaml.safe_load = lambda text: _json.loads(text) if text else None
    yaml.load = lambda text, *a, **k: _json.loads(text) if text else None
    yaml.safe_dump = lambda data, *a, **k: _json.dumps(data)
    yaml.dump = lambda data, *a, **k: _json.dumps(data)

    # --- mcp / mcp_types: only structural types are touched at import -----
    class _StubAny:
        """Stand-in for arbitrary imported classes/functions from a missing package."""

        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __call__(self, *args, **kwargs):
            return _StubAny()

    class _LazyModule(types.ModuleType):
        def __getattr__(self, name):
            # Libraries commonly probe optional deps for __version__/__file__.
            if name == '__version__':
                return '0.0.0-stub'
            if name in ('__file__', '__path__'):
                raise AttributeError(name)
            if name.startswith('__'):
                raise AttributeError(name)
            return type(name, (_StubAny,), {})

    # --- email_validator: pydantic's EmailStr requires a functional module --
    email_validator = _ensure_module('email_validator')
    email_validator.__version__ = '2.2.0'
    email_validator.__path__ = []

    class EmailNotValidError(ValueError):
        pass

    def validate_email(email, **_kwargs):
        if not isinstance(email, str) or '@' not in email:
            raise EmailNotValidError('invalid email')
        local, _, domain = email.partition('@')
        return email, {'local_part': local, 'domain': domain}

    email_validator.EmailNotValidError = EmailNotValidError
    email_validator.validate_email = validate_email

    class _CachedProperty:
        def __init__(self, func):
            self.func = func

        def __get__(self, instance, owner=None):
            if instance is None:
                return self
            value = self.func(instance)
            setattr(instance, self.func.__name__, value)
            return value

    email_validator.cached_property = _CachedProperty

    # --- bs4: the real package eagerly imports unavailable html5lib/lxml ---
    # Provide a small stdlib-backed BeautifulSoup sufficient for the
    # changelog/link parsing performed at import time and in tests.
    from html.parser import HTMLParser as _StdlibHTMLParser

    bs4 = _ensure_module('bs4')
    bs4.__path__ = []

    class _Tag:
        def __init__(self, name='', attrs=None):
            self.name = name
            self.attrs = dict(attrs or {})
            self.children = []
            self.string = None
            self.text = ''

        def get_text(self, separator='', strip=False):
            parts = [self.text] if self.text else []
            parts.extend(child.get_text(separator, strip) for child in self.children)
            value = separator.join(part for part in parts if part)
            return value.strip() if strip else value

        def find_all(self, name=None, **kwargs):
            found = []

            def _walk(tag):
                for child in getattr(tag, 'children', []):
                    if name is None or child.name == name:
                        if not kwargs or all(child.attrs.get(k) == v for k, v in kwargs.items()):
                            found.append(child)
                    _walk(child)

            _walk(self)
            return found

        def find_next_sibling(self, name=None, **kwargs):
            for child in self.children:
                if name is None or child.name == name:
                    return child
            return None

    class _BeautifulSoupParser(_StdlibHTMLParser):
        def __init__(self):
            super().__init__()
            self.root = _Tag('[document]')
            self.stack = [self.root]

        def handle_starttag(self, tag, attrs):
            node = _Tag(tag, dict(attrs))
            self.stack[-1].children.append(node)
            self.stack.append(node)

        def handle_endtag(self, tag):
            for depth in range(len(self.stack) - 1, 0, -1):
                if self.stack[depth].name == tag:
                    del self.stack[depth:]
                    break

        def handle_data(self, data):
            parent = self.stack[-1]
            parent.text += data
            if data.strip():
                parent.string = data

    class BeautifulSoup(_Tag):
        def __init__(self, markup='', features=None, *args, **kwargs):
            super().__init__('[document]')
            parser = _BeautifulSoupParser()
            parser.feed(markup or '')
            doc = parser.root
            self.name = doc.name
            self.children = doc.children
            self.text = doc.text

    bs4.BeautifulSoup = BeautifulSoup

    class _BeautifulSoupFeature:
        pass

    bs4.FeatureNotFound = type('FeatureNotFound', (ValueError,), {})

    # --- mcp / mcp_types: only structural types are touched at import -----
    for dotted in (
        'mcp',
        'mcp.shared',
        'mcp.shared.auth',
        'mcp.shared.message',
        'mcp.client',
        'mcp.client.streamable_http',
        'mcp.types',
        'mcp_types',
    ):
        module = _LazyModule(dotted)
        module.__path__ = []
        sys.modules[dotted] = module

    # --- Optional third-party stacks absent from this environment ---------
    # A meta path finder auto-creates lazy modules for these explicitly
    # missing namespaces and their submodules, so import-time references
    # resolve without the real package. Genuinely installed packages and
    # their optional dependencies are never intercepted, which keeps real
    # libraries (e.g. urllib3's optional zstd import) behaving correctly.
    optional_roots = frozenset(
        {
            'asyncssh',
            'azure',
            'black',
            'boto3',
            'botocore',
            'chromadb',
            'colbert',
            'elasticsearch',
            'ftfy',
            'grpc',
            'httpx2',
            'jsonschema',
            'langchain_classic',
            'langchain_community',
            'langchain_core',
            'langchain_openai',
            'langchain_anthropic',
            'langchain_text_splitters',
            'ldap3',
            'mcp',
            'mcp_types',
            'opensearchpy',
            'oracledb',
            'pinecone',
            'pycrdt',
            'pymilvus',
            'qdrant_client',
            're2',
            'referencing',
            'sentence_transformers',
            'sklearn',
            'starlette_compress',
            'torch',
            'transformers',
            'validators',
            'weaviate',
            'websockets',
            'yaml',
            'docx',
            'pptx',
            'openpyxl',
            'pypdf',
            'fitz',
            'rouge',
            'speech_recognition',
            'pydub',
            'redis',
            'httpx_sse',
            'dateutil',
        }
    )

    class _OptionalPackageFinder:
        APP_ROOTS = ('open_webui',)

        def find_module(self, fullname, path=None):  # legacy hook, kept for completeness
            return self

        def find_spec(self, fullname, path=None, target=None):
            import importlib.machinery as _machinery

            top_level = fullname.split('.')[0]
            if top_level in self.APP_ROOTS or top_level not in optional_roots:
                return None
            if fullname in sys.modules:
                return None

            module = _LazyModule(fullname)
            module.__path__ = [fullname]
            sys.modules[fullname] = module
            return _machinery.ModuleSpec(fullname, loader=_StaticLoader(module))

    class _StaticLoader:
        def __init__(self, module):
            self.module = module

        def create_module(self, spec):
            return self.module

        def exec_module(self, module):
            return None

    sys.meta_path.append(_OptionalPackageFinder())

    # Libraries such as pydantic probe optional dependencies via
    # importlib.metadata.version(); an auto-stubbed package has no real
    # distribution metadata, so make these lookups degrade gracefully
    # instead of raising PackageNotFoundError.
    import importlib.metadata as _importlib_metadata

    _real_version = _importlib_metadata.version
    _real_distribution = _importlib_metadata.distribution

    # Distribution versions for functional stubs that real libraries
    # require to satisfy minimum-version probes (e.g. pydantic + email).
    _stub_distribution_versions = {'email-validator': '2.2.0'}

    def _safe_version(distribution_name):
        if distribution_name in _stub_distribution_versions:
            return _stub_distribution_versions[distribution_name]
        try:
            return _real_version(distribution_name)
        except _importlib_metadata.PackageNotFoundError:
            return '0.0.0'

    class _DummyDistribution:
        def __init__(self, name):
            self.metadata = {'Name': name}
            self.version = _stub_distribution_versions.get(name, '0.0.0')

        def locate_file(self, *_args, **_kwargs):
            return None

    def _safe_distribution(distribution_name):
        try:
            return _real_distribution(distribution_name)
        except _importlib_metadata.PackageNotFoundError:
            return _DummyDistribution(distribution_name)

    _importlib_metadata.version = _safe_version
    _importlib_metadata.distribution = _safe_distribution


_install_lightweight_stubs()

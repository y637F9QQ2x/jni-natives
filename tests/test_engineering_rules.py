"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import gzip
import hashlib
import io
import json
import os
import sys
import tokenize
import unicodedata
import zlib

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "jni_natives")


def _python_files(base: str) -> list:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(name for name in subdirectories if name not in ("__pycache__", ".pytest_cache"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return found


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
BN_FILES = {os.path.join(PACKAGE, name) for name in ("bn_adapter.py", "plugin.py")}
CORE_MODULES = ("errors", "reader", "model", "memory", "elf", "relocs", "jni", "scan", "bind", "report")


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list:
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def test_the_required_layout_exists():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {"__init__.py", "jni_natives/__init__.py", "jni_natives/bn_adapter.py", "jni_natives/plugin.py",
            "jni_natives/core/__init__.py"} | {f"jni_natives/core/{m}.py" for m in CORE_MODULES} <= names
    tests = {_rel(path) for path in TEST_FILES}
    assert {"tests/conftest.py", "tests/fake_binaryninja/binaryninja/__init__.py", "tests/test_adapter.py",
            "tests/test_plugin.py", "tests/test_manifest.py", "tests/test_registration.py",
            "tests/test_core_fuzz.py", "tests/test_api_conformance.py", "tests/test_engineering_rules.py",
            "tests/test_core_fixtures.py"} <= tests
    for module in CORE_MODULES:
        assert f"tests/test_core_{module}.py" in tests, module


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            assert level == 1, f"{_rel(path)}: core modules import only their siblings"
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", f"{_rel(path)} imports binaryninja"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports the non-stdlib module {module}"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_never_mentions_binaryninja_imports(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "import binaryninja" not in source and "from binaryninja" not in source


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "jni_natives", f"{_rel(path)} imports its own package absolutely"
        if top == "binaryninja":
            assert path in BN_FILES, f"{_rel(path)} must not import binaryninja"
        else:
            assert top != "binaryninjaui", f"{_rel(path)} must not import binaryninjaui"
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


def test_entry_point_has_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1 and first.module == "jni_natives.plugin"
    assert [(alias.name, alias.asname) for alias in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {"subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc",
                     "requests", "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio"}
DANGEROUS_OS = {"system", "popen", "startfile", "remove", "unlink"}
#: Whole families: os.spawnl/spawnv/spawnle/..., os.execv/execvp/execle/..., os.posix_spawn(p), os.fork/forkpty.
DANGEROUS_OS_PREFIXES = ("spawn", "exec", "posix_spawn", "fork")


def _dangerous_os(name: str) -> bool:
    return name in DANGEROUS_OS or name.startswith(DANGEROUS_OS_PREFIXES)


def _forbidden(tree: ast.AST) -> list:
    """What in ``tree`` runs dynamic code, starts processes, deletes files or opens the network."""
    problems = []
    for level, module, names in _imports(tree):
        if not level and module.split(".")[0] in DANGEROUS_MODULES:
            problems.append(f"imports {module}")
        if not level and module == "os":
            problems += [f"imports os.{name}" for name in names if _dangerous_os(name)]
        if not level and module == "builtins":
            problems += [f"imports builtins.{name}" for name in names if name in DANGEROUS_CALLS]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in DANGEROUS_CALLS:
                problems.append(f"{node.lineno} calls {func.id}")
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id == "os" and _dangerous_os(func.attr):
                    problems.append(f"{node.lineno} calls os.{func.attr}")
                if func.value.id == "builtins" and func.attr in DANGEROUS_CALLS:
                    problems.append(f"{node.lineno} calls builtins.{func.attr}")
                if func.value.id == "importlib" and func.attr == "import_module":
                    problems.append(f"{node.lineno} calls importlib.import_module")
    return problems


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_network_or_telemetry(path):
    assert _forbidden(_tree(path)) == [], _rel(path)


def test_the_forbidden_call_check_catches_indirect_forms():
    snippet = ("from os import execvp, path\nfrom builtins import eval as run\nimport builtins, os\n"
               "builtins.eval(x)\nos.posix_spawnp(a, b, c, d)\nos.forkpty()\nos.spawnvpe(1, a, b, c)\n"
               "os.path.join(a)\n")
    problems = _forbidden(ast.parse(snippet))
    assert problems == ["imports os.execvp", "imports builtins.eval", "4 calls builtins.eval",
                        "5 calls os.posix_spawnp", "6 calls os.forkpty", "7 calls os.spawnvpe"]
    assert _forbidden(ast.parse("import os\nos.path.exists(p)\nos.getcwd()\n")) == []


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open", f"{_rel(path)}:{node.lineno} opens a file"
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("write_text", "write_bytes", "read_text", "read_bytes", "mkdir"), _rel(path)


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_module_level_mutable_state(path):
    """Module-level names in the core are bound once to immutable values (or functions/classes)."""
    tree = _tree(path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if names == ["__all__"]:
            continue
        assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (
            f"{_rel(path)}:{node.lineno} binds a mutable container at module level")
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in {"list", "dict", "set", "bytearray", "defaultdict"}, f"{_rel(path)}:{node.lineno}"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Global,)), f"{_rel(path)}:{node.lineno} uses global state"
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            raise AssertionError(f"{_rel(path)} extends __all__ at run time")


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_raises_only_its_own_errors_or_argument_errors(path):
    allowed = {"ParseError", "LimitError", "AnalysisCancelled", "TypeError", "ValueError"}
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            assert name in allowed, f"{_rel(path)}:{node.lineno} raises {name}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_the_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path, feature_version=(3, 10))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Match)], "keep to if/elif"


NEWER_NAMES = {
    ("typing", "Self"), ("typing", "override"), ("typing", "Never"), ("typing", "LiteralString"),
    ("typing", "assert_never"), ("typing", "reveal_type"), ("typing", "TypeVarTuple"), ("typing", "Unpack"),
    ("typing", "TypeAliasType"), ("datetime", "UTC"), ("itertools", "batched"), ("enum", "StrEnum"),
    ("contextlib", "chdir"), ("hashlib", "file_digest"), ("asyncio", "TaskGroup"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for _, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


def _quote(token_text: str) -> str:
    return token_text.lstrip("rRbBuUfF")[:1]


@pytest.mark.skipif(not hasattr(tokenize, "FSTRING_START"),
                    reason="Python < 3.12 already refuses to compile PEP 701 f-strings")
@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_fstrings_are_python_310_compatible(path):
    """No PEP 701 f-strings: no reused quote character or backslash inside a replacement field."""
    problems = []
    quotes = []
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.FSTRING_START:
            if quotes and _quote(token.string) == quotes[-1]:
                problems.append((token.start, token.string))
            quotes.append(_quote(token.string))
        elif token.type == tokenize.FSTRING_END and quotes:
            quotes.pop()
        elif quotes and token.type == tokenize.STRING:
            if _quote(token.string) == quotes[-1] or "\\" in token.string:
                problems.append((token.start, token.string))
    assert not problems, problems


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_postpone_annotations(path):
    tree = _tree(path)
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        return
    assert any(isinstance(node, ast.ImportFrom) and node.module == "__future__" and
               any(a.name == "annotations" for a in node.names) for node in tree.body), _rel(path)


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_invisible_or_bidi_characters_in_sources(path):
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert not [(i, hex(ord(c))) for i, c in enumerate(text) if unicodedata.category(c) == "Cf"]


def test_text_files_are_utf8_lf_without_bom():
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in ("__pycache__", ".pytest_cache", ".git")]
        for name in files:
            if name.endswith((".py", ".md", ".json", ".toml", ".yml", ".c", ".sh")) or \
                    name in ("LICENSE", ".gitignore", ".gitattributes"):
                with open(os.path.join(directory, name), "rb") as handle:
                    raw = handle.read()
                assert not raw.startswith(b"\xef\xbb\xbf"), name
                assert b"\r" not in raw, f"{name} has CR line endings"
                raw.decode("utf-8")


DATA_DIR = os.path.join(ROOT, "tests", "data")
#: Signs of a machine's paths (home directories, user profiles, this workspace) that no shipped file may contain;
#: spelled in pieces so that this file does not match itself.
MACHINE_PATHS = tuple(a + b for a, b in ((b"/ho", b"me/"), (b"/Us", b"ers/"), (b"/ro", b"ot/"), (b":\\Us", b"ers"),
                                         (b":/Us", b"ers"), (b"AppD", b"ata"), (b":/To", b"ols"),
                                         (b":\\To", b"ols")))


def _data_files() -> list:
    found = []
    for directory, subdirectories, files in os.walk(DATA_DIR):
        subdirectories[:] = sorted(subdirectories)
        found.extend(os.path.join(directory, name) for name in sorted(files))
    return found


def _contents(path: str) -> bytes:
    """A test data file's bytes, unpacked when it is stored gzip- or zlib-compressed."""
    with open(path, "rb") as handle:
        raw = handle.read()
    if path.endswith(".gz"):
        raw = gzip.decompress(raw)
        if path.endswith(".zlib.gz"):
            raw = zlib.decompress(raw)
    return raw


def test_bundled_test_data_is_small_documented_and_free_of_machine_paths():
    with open(os.path.join(DATA_DIR, "PROVENANCE.md"), encoding="utf-8") as handle:
        provenance = handle.read()
    for path in _data_files():
        assert os.path.getsize(path) <= 64 * 1024, _rel(path)
        raw = _contents(path)
        for needle in MACHINE_PATHS:
            assert needle not in raw, (_rel(path), needle)
    for name in sorted(os.listdir(DATA_DIR)):
        if name != "PROVENANCE.md":
            assert f"`{name}`" in provenance or f"`{name}/`" in provenance, f"PROVENANCE.md does not describe {name}"


def test_stored_fixture_binaries_match_their_records():
    with open(os.path.join(DATA_DIR, "fixtures.json"), encoding="utf-8") as handle:
        records = json.load(handle)
    stored = sorted(name[:-3] for name in os.listdir(DATA_DIR) if name.endswith(".gz"))
    assert sorted(records) == stored
    for name, record in records.items():
        with open(os.path.join(DATA_DIR, name + ".gz"), "rb") as handle:
            raw = gzip.decompress(handle.read())
        assert (hashlib.sha256(raw).hexdigest(), len(raw)) == (record["sha256"], record["size"]), name


#: What .gitignore keeps out of the repository (never shipped), and compressed fixtures (checked unpacked above).
UNSHIPPED_DIRECTORIES = {".git", "__pycache__", ".pytest_cache", "htmlcov", "dist"}
UNSHIPPED_FILES = (".coverage", ".pyc", ".bndb", ".gz")


def _repository_text_files() -> list:
    """Every file the repository ships except the compressed fixtures: all of them must be UTF-8 text."""
    found = []
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = sorted(name for name in subdirectories
                                   if name not in UNSHIPPED_DIRECTORIES and not name.endswith(".egg-info"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if not name.endswith(UNSHIPPED_FILES))
    return found


REPOSITORY_FILES = _repository_text_files()


def _text(path: str) -> str:
    with open(path, "rb") as handle:
        return handle.read().decode("utf-8")


def test_every_shipped_file_is_scanned():
    names = {_rel(path) for path in REPOSITORY_FILES}
    assert {".github/PROVENANCE.md", "tests/fake_binaryninja/PROVENANCE.md", ".github/workflows/ci.yml",
            ".github/workflows/release.yml", "tests/data/src/jni_table.c", "tests/data/src/build.sh",
            "tests/data/fixtures.json", "pyproject.toml", ".gitignore", ".gitattributes", "LICENSE"} <= names
    assert set(map(_rel, PACKAGE_FILES + TEST_FILES)) <= names


@pytest.mark.parametrize("path", REPOSITORY_FILES, ids=_rel)
def test_shipped_files_name_no_machine_paths(path):
    raw = _text(path).encode("utf-8")
    for needle in MACHINE_PATHS:
        assert needle not in raw, (_rel(path), needle)


ATTRIBUTION_PHRASES = ("co-authored" + "-by", "generated " + "with", "anthro" + "pic", "cl" + "aude",
                       "ai" + "-generated", "chat" + "gpt", "open" + "ai")
"""Spelled in pieces so that this file does not match itself."""


@pytest.mark.parametrize("path", REPOSITORY_FILES, ids=_rel)
def test_no_ai_attribution_anywhere(path):
    lowered = _text(path).lower()
    for phrase in ATTRIBUTION_PHRASES:
        assert phrase not in lowered, f"{_rel(path)} mentions {phrase!r}"


def test_no_author_byline_in_the_readme():
    """The author's name belongs in LICENSE and the plugin.json author field only, never in README prose."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    assert "Kazuma Matsumoto" not in readme and "Matsumoto" not in readme
    assert "MIT, see [LICENSE](LICENSE)." in readme


def test_the_readme_credits_the_prior_art():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    prior_art = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    for project in ("github.com/Ayrx/binja-JNIAnalyzer", "github.com/nyxFault/JNIAtlas", "github.com/lief-project/LIEF",
                    "github.com/FranciscoSalesCarvalho/ghidra-jni-autotyper", "github.com/nighthawkk/JNISleuth-MCP",
                    "github.com/Ayrx/trace_registernatives", "github.com/Ayrx/JNIAnalyzer",
                    "github.com/applicazza/JNIDA", "github.com/evilpan/jni_helper", "github.com/r0ny123/demangle",
                    "github.com/chame1eon/jnitrace", "github.com/deathmemory/fridaRegstNtv"):
        assert project in prior_art, project
    for credit in ("Terry Chia", "nyxFault", "Romain Thomas", "Vector 35", "Francisco Sales Carvalho", "nighthawkk",
                   "applicazza", "evilpan", "r0ny123", "chame1eon", "deathmemory", "PNF Software", "MIT license",
                   "Apache-2.0 license", "analysis.jni.applyTypes"):
        assert credit in prior_art, credit
    assert "No code from these projects is used" in prior_art
    assert "Java Native Interface Specification" in prior_art and "Java Virtual Machine Specification" in prior_art
    assert "not affiliated with or endorsed by" in prior_art


@pytest.mark.parametrize("path", REPOSITORY_FILES, ids=_rel)
def test_no_long_dashes_in_published_text(path):
    """No em-dash or en-dash in any shipped file (README, plugin.json, code, tests, workflows, fixtures)."""
    text = _text(path)
    assert chr(0x2014) not in text and chr(0x2013) not in text, _rel(path)


THIRD_PARTY_NOTICES = {
    ".github/PROVENANCE.md": "Copyright (c) <year> <copyright holders>",
    "tests/fake_binaryninja/PROVENANCE.md": "Copyright (c) 2015-2026 Vector 35 Inc",
}


@pytest.mark.parametrize("path, copyright_line", sorted(THIRD_PARTY_NOTICES.items()))
def test_third_party_notices_are_kept_and_named_in_the_readme(path, copyright_line):
    with open(os.path.join(ROOT, *path.split("/")), encoding="utf-8") as handle:
        notice = handle.read()
    assert copyright_line in notice and "Permission is hereby granted, free of charge" in notice
    assert "not affiliated with or endorsed by Vector 35" in notice
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        license_section = handle.read().split("\n## License\n", 1)[1]
    assert f"`{path}`" in license_section and license_section.rstrip("\n").endswith("MIT, see [LICENSE](LICENSE).")


def test_the_fake_api_is_the_one_under_test():
    import binaryninja

    assert getattr(binaryninja, "FAKE", False)
    assert os.path.abspath(binaryninja.__file__).startswith(os.path.join(ROOT, "tests", "fake_binaryninja"))

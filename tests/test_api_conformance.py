"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
import re
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "jni_natives"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register", "register_for_address"],
    ("settings.py", "Settings"): ["register_group", "register_setting", "contains", "get_bool", "get_integer"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): ["read", "get_symbols_of_type", "get_symbols_by_name", "get_symbol_at",
                                      "define_user_symbol", "define_auto_symbol", "get_comment_at", "set_comment_at",
                                      "get_data_var_at", "define_user_data_var", "parse_type_string",
                                      "parse_types_from_string", "define_user_type", "get_type_by_name",
                                      "store_metadata", "query_metadata", "undoable_transaction",
                                      "begin_undo_actions", "commit_undo_actions", "revert_undo_actions",
                                      "show_markdown_report", "get_code_refs", "add_user_data_ref",
                                      "get_function_at", "create_user_function", "get_view_of_type", "get_tag_type",
                                      "create_tag_type", "get_segment_at"],
    ("function.py", "Function"): ["get_comment_at", "set_comment_at", "set_user_type", "add_tag",
                                  "get_function_tags", "get_parameter_at"],
    ("platform.py", "Platform"): ["get_associated_platform_by_address"],
    ("mediumlevelil.py", "MediumLevelILFunction"): ["get_ssa_var_definition"],
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "Type"): ["array"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "arch", "platform", "file", "segments", "sections",
                                      "address_size", "endianness", "session_data", "view_type", "parent_view",
                                      "image_base", "original_image_base"],
    ("binaryview.py", "Segment"): ["start", "end", "data_length", "readable", "writable", "executable"],
    ("binaryview.py", "Section"): ["name", "start", "end", "semantics"],
    ("binaryview.py", "ReferenceSource"): ["function", "address"],
    ("binaryview.py", "CoreDataVariable"): ["type", "address", "auto_discovered"],
    ("binaryview.py", "TagType"): ["name", "icon"],
    ("binaryview.py", "Tag"): ["data", "type"],
    ("function.py", "Function"): ["start", "symbol", "has_user_type", "return_type", "mlil", "callee_addresses",
                                  "parameter_vars", "is_thunk", "platform", "type"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("types.py", "CoreSymbol"): ["name", "raw_name", "full_name", "short_name", "address", "type", "auto"],
    ("types.py", "Type"): ["width"],
    ("platform.py", "Platform"): ["name", "arch"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
    ("variable.py", "RegisterValue"): ["type", "value"],
    ("mediumlevelil.py", "SSAVariable"): ["var", "version"],
    ("mediumlevelil.py", "MediumLevelILFunction"): ["instructions", "ssa_form"],
    ("mediumlevelil.py", "MediumLevelILInstruction"): ["operation", "address", "ssa_form", "value",
                                                       "detailed_operands"],
    ("mediumlevelil.py", "MediumLevelILCall"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILCallSsa"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILCallUntyped"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILCallUntypedSsa"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILTailcall"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILTailcallSsa"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILTailcallUntyped"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILTailcallUntypedSsa"): ["dest", "params"],
    ("mediumlevelil.py", "MediumLevelILVarPhi"): ["dest", "src"],
    ("mediumlevelil.py", "MediumLevelILLoadStruct"): ["src", "offset"],
    ("mediumlevelil.py", "MediumLevelILLoadStructSsa"): ["src", "offset"],
    ("mediumlevelil.py", "MediumLevelILLoad"): ["src"],
    ("mediumlevelil.py", "MediumLevelILLoadSsa"): ["src"],
    ("mediumlevelil.py", "MediumLevelILConst"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILConstPtr"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILImport"): ["constant"],
    ("mediumlevelil.py", "MediumLevelILExternPtr"): ["constant", "offset"],
    ("mediumlevelil.py", "MediumLevelILBinaryBase"): ["left", "right"],
    ("mediumlevelil.py", "MediumLevelILUnaryBase"): ["src"],
    ("mediumlevelil.py", "MediumLevelILVarSsa"): ["src"],
    ("mediumlevelil.py", "MediumLevelILSetVarSsa"): ["dest", "src"],
}
ENUMS = ["Endianness", "MessageBoxButtonResult", "MessageBoxButtonSet", "MessageBoxIcon", "SegmentFlag",
         "SymbolType", "SettingsScope", "SectionSemantics", "RegisterValueType", "MediumLevelILOperation",
         "MetadataStoreFlag", "SymbolBinding"]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    """Each attribute is a property (or a dataclass field): the adapter reads it with ``getattr`` inside broad
    ``except`` blocks, so an attribute that became a method would fail silently."""
    real = _class(_tree(module), cls)
    properties = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and
                  any(_is_property(d) for d in n.decorator_list)}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assert name in properties | annotated, f"{cls}.{name} is not a property of the real API"


def _is_property(decorator) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
    return name in ("property", "cached_property")


def test_type_parser_result_fields():
    real = _class(_tree("typeparser.py"), "BasicTypeParserResult")
    fields = [n.target.id for n in real.body if isinstance(n, ast.AnnAssign)]
    assert fields == ["types", "variables", "functions"]
    assert set(inspect.signature(fake.BasicTypeParserResult).parameters) == set(fields)


def _enum_values(name):
    real = _class(_tree("enums.py"), name)
    return {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
            if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= _enum_values(name).items()


def test_the_il_operations_the_adapter_names_exist():
    """Every ``MLIL_*`` name in the adapter is a real operation (the adapter reads ``X`` and ``X_SSA`` alike)."""
    real = _enum_values("MediumLevelILOperation")
    source = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    names = set(re.findall(r'"(MLIL_[A-Z_]+)"', source))
    assert {"MLIL_CALL", "MLIL_LOAD_STRUCT", "MLIL_VAR", "MLIL_SET_VAR", "MLIL_CONST_PTR"} <= names
    for name in names:
        assert name in real or f"{name}_SSA" in real, name
        assert name in fake.MediumLevelILOperation.__members__ or \
            f"{name}_SSA" in fake.MediumLevelILOperation.__members__, name


def test_the_value_and_symbol_kinds_the_adapter_names_exist():
    source = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    values = _enum_values("RegisterValueType")
    assert {"ConstantValue", "ConstantPointerValue"} <= set(values)
    symbols = _enum_values("SymbolType")
    for name in re.findall(r'"([A-Za-z]+Symbol)"', source):
        assert name in symbols, name


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "Type", "log_info",
                    "SectionSemantics", "Endianness"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def test_bv_methods_the_plugin_calls_exist_in_the_real_api():
    """Every ``bv.<method>(...)`` (also through ``getattr(bv, "...")``) is a real BinaryView member."""
    real = _class(_tree("binaryview.py"), "BinaryView")
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and \
                    ((isinstance(node.args[0], ast.Name) and node.args[0].id == "bv") or
                     (isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "bv")):
                called.add(node.args[1].value)
    assert called and called <= defined, called - defined
    assert {"get_code_refs", "add_user_data_ref", "create_user_function", "define_user_data_var"} <= called


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` calls fit the real parameter lists."""
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "Symbol": ("types.py", "Symbol", "__init__"),
        "Settings": ("settings.py", "Settings", "__init__"),
    }
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bn"):
                continue
            name = node.func.attr
            if name not in targets:
                continue
            seen.add(name)
            module, cls, function = targets[name]
            body = _class(_tree(module), cls).body if cls else _tree(module).body
            real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
            params = [p for p in _real_params(real) if p != "handle"]
            assert len(node.args) <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"show_message_box", "show_markdown_report", "Symbol", "Settings"} <= seen


def test_type_constructors_the_adapter_calls():
    real = _class(_tree("types.py"), "Type")
    methods = {n.name: n for n in real.body if isinstance(n, ast.FunctionDef)}
    assert _real_params(methods["array"]) == ["type", "count"]
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert "bn.Type.array(base, len(table.entries))" in adapter


def test_reference_and_platform_calls_take_the_arguments_the_adapter_passes():
    real = _class(_tree("binaryview.py"), "BinaryView")
    methods = {n.name: n for n in real.body if isinstance(n, ast.FunctionDef)}
    assert _real_params(methods["get_code_refs"]) == ["addr", "length", "max_items"]
    assert _real_params(methods["add_user_data_ref"]) == ["from_addr", "to_addr"]
    assert _real_params(methods["create_user_function"]) == ["addr", "plat"]
    assert _real_params(methods["create_tag_type"]) == ["name", "icon"]
    platform = _class(_tree("platform.py"), "Platform")
    method = next(n for n in platform.body if isinstance(n, ast.FunctionDef) and
                  n.name == "get_associated_platform_by_address")
    assert _real_params(method) == ["addr"]
    returns = [n for n in ast.walk(method) if isinstance(n, ast.Return)]
    assert returns and all(isinstance(r.value, ast.Tuple) and len(r.value.elts) == 2 for r in returns)
    function = _class(_tree("function.py"), "Function")
    add_tag = next(n for n in function.body if isinstance(n, ast.FunctionDef) and n.name == "add_tag")
    assert _real_params(add_tag)[:2] == ["tag_type", "data"]

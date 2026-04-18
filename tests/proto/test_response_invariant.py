"""Static enforcement: ``success=False`` responses must carry an error.

Audit item (Track C guardrail): every proto response returned with
``success=False`` is required to carry a populated error field so the
caller can tell *why* the call failed. The silent-stub bugs in audit
items #11 and #13 were both of this shape:

    return LossResult(success=False)               # <- no reason
    return SaveCheckpointResponse(success=False)   # <- no reason

This test AST-walks every production Python file under ``distensor/``
(excluding tests, ``__pycache__``, and generated ``*_pb2.py`` files)
and finds any call expression that is the value of a ``return`` node
AND has ``success=False`` as a keyword argument. For each such call,
it requires at least one of ``error``, ``error_code``, ``error_message``,
or ``code`` to also be present.

Known limitations:
- Only checks direct ``return X(...)`` calls. ``r = X(success=False);
  return r`` would evade this rule. (Rare pattern; a grep exists to
  catch it if it becomes common.)
- Only checks keyword-argument presence, not value. ``error=""`` or
  ``error=Error()`` with an empty message would pass this test despite
  technically violating the "non-empty" part of the invariant. Catching
  that statically requires structural value analysis and is out of
  scope; adding a concrete test at the handler level is the right
  place for the semantic check.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DISTENSOR_DIR = REPO_ROOT / "distensor"

# Kwargs that satisfy the "carries an error" side of the invariant.
# ``message`` is included because several non-proto failure dataclasses
# (e.g. ``RevocationResult``) use a flat ``message: str`` field instead of a
# nested ``Error`` submessage — the invariant is "communicate *why* it
# failed", not a specific field-shape.
ERROR_KWARGS = frozenset({"error", "error_code", "error_message", "code", "message"})

# Files excluded from the check (generated code, tests, caches).
EXCLUDE_DIR_PARTS = frozenset({"tests", "__pycache__"})
EXCLUDE_FILENAME_SUFFIXES = ("_pb2.py", "_pb2_grpc.py")


def _iter_production_py_files() -> list[Path]:
    """Yield every .py file under ``distensor/`` that counts as prod code."""
    out: list[Path] = []
    for py in DISTENSOR_DIR.rglob("*.py"):
        if any(part in EXCLUDE_DIR_PARTS for part in py.parts):
            continue
        if py.name.endswith(EXCLUDE_FILENAME_SUFFIXES):
            continue
        out.append(py)
    return out


def _call_has_kwarg(call: ast.Call, name: str) -> bool:
    return any(kw.arg == name for kw in call.keywords)


def _call_kwarg_value(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def _is_success_false(call: ast.Call) -> bool:
    value = _call_kwarg_value(call, "success")
    return isinstance(value, ast.Constant) and value.value is False


def _carries_error_kwarg(call: ast.Call) -> bool:
    return any(_call_has_kwarg(call, k) for k in ERROR_KWARGS)


def _walk_returned_calls(tree: ast.AST):
    """Yield every ``ast.Call`` that is the value of a ``return`` node."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
            yield node.value


def _find_violations(tree: ast.AST) -> list[ast.Call]:
    return [
        call
        for call in _walk_returned_calls(tree)
        if _is_success_false(call) and not _carries_error_kwarg(call)
    ]


def test_no_success_false_response_without_error_kwarg() -> None:
    """Every ``return X(success=False)`` must also populate an error kwarg.

    Failure mode this locks: a service handler that silently says "that
    didn't work" without telling the caller *why*. The bugs the audit
    chased in #11 and #13 were exactly this shape.
    """
    violations: list[str] = []
    for path in _iter_production_py_files():
        try:
            tree = ast.parse(path.read_text(), filename=str(path))
        except SyntaxError as e:
            pytest.fail(f"Failed to parse {path}: {e}")

        for call in _find_violations(tree):
            # Pretty name for the constructed type (may be Attribute or Name).
            func_str = ast.unparse(call.func)
            rel = path.relative_to(REPO_ROOT)
            violations.append(f"{rel}:{call.lineno}  return {func_str}(success=False, ...)")

    if violations:
        pretty = "\n  ".join(violations)
        raise AssertionError(
            "Proto response invariant violated — return X(success=False) without "
            "error / error_code / error_message / code kwarg.\n"
            "Every failure response MUST tell the caller why it failed.\n\n  " + pretty
        )


def test_checker_catches_known_bad_pattern() -> None:
    """Sanity test: the checker itself rejects the exact pattern it hunts.

    Parses a synthetic snippet and confirms we'd have caught audit
    items #11 and #13 if the fixes hadn't landed.
    """
    src = """
def handler():
    return LossResult(success=False)
"""
    tree = ast.parse(src)
    violations = _find_violations(tree)
    assert len(violations) == 1
    assert ast.unparse(violations[0].func) == "LossResult"


def test_checker_passes_pattern_with_error_kwarg() -> None:
    """Sanity test: the checker doesn't flag well-formed failure responses."""
    src = """
def handler():
    return MyResponse(success=False, error=Error(message="boom"))
"""
    tree = ast.parse(src)
    assert _find_violations(tree) == []


def test_checker_passes_error_code_variant() -> None:
    """``error_code`` alone (without ``error``) satisfies the invariant."""
    src = """
def handler():
    return MyResponse(success=False, error_code=42)
"""
    tree = ast.parse(src)
    assert _find_violations(tree) == []

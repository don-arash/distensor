"""Bidirectional mapping between dotted module names and sanitized flat names.

The flattening pass in :mod:`distensor.training.stage_compiler` and the TP
graph transform in :mod:`distensor.graph.tp_transform` both need to convert
between hierarchical names like ``blocks.0.attn.q_proj`` and Python-attribute-
safe names like ``blocks__0__attn__q_proj``. ``NameMap`` centralizes that
contract and rejects ambiguous inputs (names that already contain the ``__``
separator, or two names that sanitize to the same flat form).

The double-underscore separator distinguishes ``blocks.0.q_proj`` from
``blocks.0_q.proj`` — using a single underscore is lossy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable

_SEP = "__"


def sanitize(name: str) -> str:
    """Replace dots with the ``__`` separator. Module-level convenience.

    Does not check for collisions; use :class:`NameMap` for that.
    """
    return name.replace(".", _SEP)


class NameMap:
    """Bidirectional dotted-name <-> sanitized-name mapping.

    Args:
        names: Original dotted names to register.

    Raises:
        ValueError: If a name already contains the ``__`` separator (which
            would create an ambiguous reverse mapping), or if two names
            sanitize to the same flat form.
    """

    def __init__(self, names: Iterable[str]) -> None:
        self._to_safe: dict[str, str] = {}
        self._to_orig: dict[str, str] = {}
        for name in names:
            if _SEP in name:
                raise ValueError(
                    f"Module name {name!r} already contains the {_SEP!r} separator; "
                    "ambiguous reverse mapping. Rename the module or escape it before "
                    "passing to NameMap."
                )
            safe = sanitize(name)
            existing = self._to_orig.get(safe)
            if existing is not None and existing != name:
                raise ValueError(
                    f"Name collision under sanitization: {existing!r} and {name!r} "
                    f"both map to {safe!r}."
                )
            self._to_safe[name] = safe
            self._to_orig[safe] = name

    def safe(self, original: str) -> str:
        """Return the sanitized form of an original dotted name."""
        try:
            return self._to_safe[original]
        except KeyError as exc:
            raise KeyError(f"NameMap: original name {original!r} not registered") from exc

    def original(self, safe: str) -> str:
        """Return the original dotted name for a sanitized form."""
        try:
            return self._to_orig[safe]
        except KeyError as exc:
            raise KeyError(f"NameMap: safe name {safe!r} not registered") from exc

    def __contains__(self, name: str) -> bool:
        return name in self._to_safe or name in self._to_orig

    def __len__(self) -> int:
        return len(self._to_safe)

    @property
    def originals(self) -> list[str]:
        return list(self._to_safe.keys())

    @property
    def safes(self) -> list[str]:
        return list(self._to_orig.keys())

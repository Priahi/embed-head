"""Runtime default for a closed set of variants."""

from __future__ import annotations

from typing import NoReturn


def exhaustive(value: object) -> NoReturn:
    """Fail when a union or enum gains a variant that has no branch."""
    raise AssertionError(f"unhandled variant: {value!r}")

"""Module entrypoint allowing `python3 -m zirconia_puck_align` execution."""

from __future__ import annotations

import os
import sys
from typing import Sequence

from .cli import main


def _default_argv(raw_argv: Sequence[str]) -> list[str]:
    if raw_argv:
        return list(raw_argv)
    default_cmd = os.environ.get("ZIRCONIA_DEFAULT_CMD", "demo").strip()
    if default_cmd in ("demo", "run", "bench", "fault-replay", "fuzz"):
        return [default_cmd]
    return ["demo"]


def run_module_entrypoint(raw_argv: Sequence[str] | None = None) -> int:
    args = _default_argv(sys.argv[1:] if raw_argv is None else raw_argv)
    return main(args)


if __name__ == "__main__":
    raise SystemExit(run_module_entrypoint())

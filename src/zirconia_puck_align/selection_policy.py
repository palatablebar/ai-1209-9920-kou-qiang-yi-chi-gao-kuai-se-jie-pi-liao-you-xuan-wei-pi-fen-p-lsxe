"""Shared selection-policy constants for the ranking composite.

Kept in a dependency-free module so both the upstream fold engine and the
downstream milling adaptation stepper can reference the same anchors without
introducing a cross-layer import (see docs/DESIGN.md DAG).
"""

from __future__ import annotations

DEFAULT_LIGHTNESS_COEFF = 0.35
DEFAULT_TRANSLUCENCY_COEFF = 0.25
DEFAULT_CHROMA_COEFF = 0.15

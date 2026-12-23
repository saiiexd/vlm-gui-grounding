"""The action format the model is trained to write, and how a click is scored.

The model answers with text such as ``click(x=0.4174, y=0.4735)``.
x and y are fractions of the image width and height (0 = left/top, 1 = right/bottom),
so the same answer is valid at any screen resolution.
"""
from __future__ import annotations

import re

_NUM = r"(-?\d*\.?\d+)"
_CLICK = re.compile(rf"click\(\s*x\s*=\s*{_NUM}\s*,\s*y\s*=\s*{_NUM}\s*\)")

PROMPT_SUFFIX = "\nAnswer with click(x=..., y=...) where x and y are between 0 and 1."


def build_prompt(instruction: str) -> str:
    """The exact user text used for training, evaluation and the live agent."""
    return instruction.strip() + PROMPT_SUFFIX


def format_click(x: float, y: float) -> str:
    return f"click(x={x:.4f}, y={y:.4f})"


def parse_click(text: str) -> tuple[float, float] | None:
    """Return (x, y) from the first click(...) in the text, or None if there is none."""
    m = _CLICK.search(text)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def is_hit(point: tuple[float, float] | None, bbox: list[float]) -> bool:
    """ScreenSpot rule: correct if the predicted point lies inside the target box.

    bbox is [x1, y1, x2, y2] in the same 0-1 units as the point.
    An answer that cannot be parsed counts as a miss.
    """
    if point is None:
        return False
    x, y = point
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2

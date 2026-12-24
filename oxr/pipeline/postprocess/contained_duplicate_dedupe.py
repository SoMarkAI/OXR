"""Drop textual children duplicated inside a structured parent block.

Layout analysis sometimes emits both a structured block (Code Block, Formula,
Table) and plain Text blocks for the same ink: code lines inside the code
block, or a Text twin of a Formula with identical geometry. The exact and
systematic dedupes miss these because the content differs in format
(markdown fences, ``\\mathrm{...}``, ``\\boxtimes`` vs ``\\bigtimes``).

A child is removed only when it is >=95% contained in the parent and its
canonicalised text is a substring of the parent's canonicalised text, so
genuinely distinct contained content (e.g. a caption over a table) survives.
"""

import re

from oxr.pipeline.models import Block, BlockType

_PARENT_TYPES = frozenset({BlockType.CODE_BLOCK, BlockType.FORMULA, BlockType.TABLE})
_CHILD_TYPES = frozenset({BlockType.TEXT, BlockType.CAPTION, BlockType.TITLE})
_PLACEHOLDERS = ("\\boxtimes", "\\bigtimes", "⊗", "⊠", "□")
_MIN_CHILD_CHARS = 4
_CONTAINMENT = 0.95


def canonicalise(content: str) -> str:
    """Reduce markdown/LaTeX/HTML wrappers to comparable plain text."""
    text = content.strip()
    text = re.sub(r"```[a-zA-Z0-9_-]*", "", text)          # code fences
    text = re.sub(r"<[^>]+>", "", text)                     # HTML tags (tables)
    for placeholder in _PLACEHOLDERS:
        text = text.replace(placeholder, "\x00")
    text = re.sub(r"\\(?:mathrm|text|mathbf|mathit|ce)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+", lambda m: m.group(0)[1:], text)  # \int -> int
    text = text.replace("$", "")
    return re.sub(r"\s+", "", text)


def _area(box: list[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _containment(child: Block, parent: Block) -> float:
    x1 = max(child.bbox[0], parent.bbox[0])
    y1 = max(child.bbox[1], parent.bbox[1])
    x2 = min(child.bbox[2], parent.bbox[2])
    y2 = min(child.bbox[3], parent.bbox[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(_area(child.bbox), 1e-9)


def dedupe_contained_duplicates(blocks: list[Block]) -> list[Block]:
    """Remove textual blocks already represented inside a structured parent."""
    parents = [
        (pos, block, canonicalise(block.content))
        for pos, block in enumerate(blocks)
        if block.type in _PARENT_TYPES and block.content.strip()
    ]
    if not parents:
        return blocks
    removed: set[int] = set()
    for pos, block in enumerate(blocks):
        if block.type not in _CHILD_TYPES:
            continue
        child_text = canonicalise(block.content)
        if len(child_text) < _MIN_CHILD_CHARS:
            continue
        for parent_pos, parent, parent_text in parents:
            if parent_pos == pos or _area(parent.bbox) < _area(block.bbox):
                continue
            if _containment(block, parent) < _CONTAINMENT:
                continue
            if child_text in parent_text:
                removed.add(pos)
                break
    if not removed:
        return blocks
    return [block for pos, block in enumerate(blocks) if pos not in removed]

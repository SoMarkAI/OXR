"""Contained-duplicate dedupe: code lines / formula twins inside parents."""
from oxr.pipeline.models import Block, BlockType, ContentFormat
from oxr.pipeline.postprocess.contained_duplicate_dedupe import (
    canonicalise, dedupe_contained_duplicates,
)


def block(idx, type_, bbox, content, fmt=ContentFormat.TEXT):
    return Block(idx=idx, type=type_, bbox=bbox, content=content, format=fmt)


def test_code_lines_inside_code_block_removed():
    blocks = [
        block(0, BlockType.CODE_BLOCK, [180, 1389, 855, 1563],
              "```\ndef parse(page):\n    result = oxr.recognize(page)\n"
              "    return result.markdown\n```", ContentFormat.MARKDOWN),
        block(1, BlockType.TEXT, [182, 1391, 522, 1435], "def parse(page):"),
        block(2, BlockType.TEXT, [267, 1449, 848, 1494], "result = oxr.recognize(page)"),
        block(3, BlockType.TEXT, [153, 1650, 1224, 1705], "Conclusion text here."),
    ]
    kept = dedupe_contained_duplicates(blocks)
    assert [b.idx for b in kept] == [0, 3]


def test_formula_text_twin_same_bbox_removed():
    blocks = [
        block(0, BlockType.FORMULA, [642, 1197, 1024, 1270],
              r"\int\boxtimes^{1}\mathrm{x}^{2}\mathrm{dx}=1/3", ContentFormat.LATEX),
        block(1, BlockType.TEXT, [642, 1197, 1024, 1270],
              r"$\int\bigtimes^{1}x^{2}\mathrm{dx}=1/3$"),
    ]
    kept = dedupe_contained_duplicates(blocks)
    assert [b.idx for b in kept] == [0]


def test_contained_but_distinct_content_kept():
    blocks = [
        block(0, BlockType.TABLE, [100, 100, 900, 500],
              "<table><tr><td>A</td><td>1</td></tr></table>", ContentFormat.HTML),
        block(1, BlockType.CAPTION, [120, 120, 880, 160],
              "Table 1. Something the table itself does not say"),
    ]
    kept = dedupe_contained_duplicates(blocks)
    assert [b.idx for b in kept] == [0, 1]


def test_not_contained_duplicate_kept():
    blocks = [
        block(0, BlockType.CODE_BLOCK, [0, 0, 500, 200],
              "```\nprint('hello world')\n```", ContentFormat.MARKDOWN),
        block(1, BlockType.TEXT, [0, 400, 500, 450], "print('hello world')"),
    ]
    kept = dedupe_contained_duplicates(blocks)
    assert [b.idx for b in kept] == [0, 1]


def test_canonicalise_wrappers():
    assert canonicalise(r"$\int\bigtimes^{1}x^{2}\mathrm{dx}=1/3$") == \
        canonicalise(r"\int\boxtimes^{1}\mathrm{x}^{2}\mathrm{dx}=1/3")
    assert canonicalise("```python\nx = 1\n```") == "x=1"

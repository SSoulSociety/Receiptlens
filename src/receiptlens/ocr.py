"""Read a receipt image with Docling and return its text line by line.

Why not `export_to_markdown()`? Docling's layout model often puts the item
names and the prices of a receipt into two different text blocks, so the
Markdown loses which price belongs to which item. Instead we take the OCR
cells (words with their positions) that Docling found on the page and build
the receipt lines ourselves: cells at the same height form one line, sorted
from left to right. A big horizontal gap becomes " | ", which helps the LLM
see the columns.
"""

from functools import lru_cache
from pathlib import Path

# EasyOCR gives low confidence to small receipt text; Docling's default (0.5)
# drops most item names. 0.1 keeps them and the LLM can handle some noise.
OCR_CONFIDENCE = 0.1


@lru_cache(maxsize=4)
def _converter(langs: tuple[str, ...]):
    # Imported here because Docling is slow to import and load.
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
    from docling.document_converter import DocumentConverter, ImageFormatOption

    options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,
        generate_parsed_pages=True,
        ocr_options=EasyOcrOptions(lang=list(langs), confidence_threshold=OCR_CONFIDENCE),
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.IMAGE],
        format_options={InputFormat.IMAGE: ImageFormatOption(pipeline_options=options)},
    )


def cells_to_lines(cells: list[tuple[str, float, float, float, float]]) -> list[str]:
    """Group (text, left, top, right, bottom) boxes into lines of text."""
    lines: list[list[tuple[str, float, float, float, float]]] = []
    for cell in sorted(cells, key=lambda c: (c[2] + c[4]) / 2):
        _, _, top, _, bottom = cell
        for line in lines:
            l_top = sum(c[2] for c in line) / len(line)
            l_bottom = sum(c[4] for c in line) / len(line)
            overlap = min(bottom, l_bottom) - max(top, l_top)
            if overlap > 0.5 * min(bottom - top, l_bottom - l_top):
                line.append(cell)
                break
        else:
            lines.append([cell])

    out = []
    for line in lines:
        line.sort(key=lambda c: c[1])
        height = sum(c[4] - c[2] for c in line) / len(line)
        text = line[0][0]
        for prev, cur in zip(line, line[1:]):
            text += (" | " if cur[1] - prev[3] > 1.5 * height else " ") + cur[0]
        out.append(text.strip())
    return [t for t in out if t]


def image_to_text(path: Path, langs: list[str]) -> str:
    result = _converter(tuple(langs)).convert(path)
    cells = []
    for page in result.pages:
        for c in page.cells or []:
            if c.text.strip():
                b = c.rect.to_bounding_box().to_top_left_origin(page.size.height)
                cells.append((c.text.strip(), b.l, b.t, b.r, b.b))
    return "\n".join(cells_to_lines(cells))

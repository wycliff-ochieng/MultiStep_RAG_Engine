# parse PDFs into blocks and remember where they came from

import re
from collections import Counter 
from dataclasses import dataclass 
import pymupdf

@dataclass
class Block:
    doc_id: str
    page: int
    bbox: tuple
    text: str
    kind: str
    font_size: float

SECTION_RE = re.compile(r"^(\d+(\.\d+)*\.?|[A-Z]\..*\.?(\d+(\.\d+)*)?)\s+\S")

def parse_pdf(path: str, doc_id: str) -> list[Block]:
    pdf = pymupdf.open(path)
    raw = []
    size_chars = Counter()

    for pno, page in enumerate(pdf, start=1):
        w, h = page.rect.width, page.rect.height

        for b in page.get_text("dict")["blocks"]:
            if b["type"] != 0:
                continue

            lines = [" ".join(s["text"] for s in line["spans"]).strip() for line in b["lines"]]
            text = "\n".join(line for line in lines if line)
            if not text:
                continue

            spans = [span for line in b["lines"] for span in line["spans"]]
            size = round(max(span["size"] for span in spans), 1)
            size_chars[size] += len(text)
            x0, y0, x1, y1 = b["bbox"]
            raw.append(Block(doc_id, pno, (x0/w, y0/h, x1/w, y1/h), text, "paragraph", size))

    if not size_chars:
        return []

    body_size = size_chars.most_common(1)[0][0]
    raw = drop_boilerplate(raw, n_pages=len(pdf))

    for blk in raw:
        first_line = blk.text.split("\n", 1)[0]
        is_big = blk.font_size > body_size * 1.15
        is_numbered = bool(SECTION_RE.match(first_line)) and len(blk.text) < 120
        if is_big or is_numbered:
            blk.kind = "heading"
    return raw

def drop_boilerplate(blocks, n_pages, threshold=0.3):
    def key(block):
        normalized_text = re.sub(r"\d+", "#", block.text)
        return (round(block.bbox[1], 2), normalized_text)

    counts = Counter(key(block) for block in blocks)
    if n_pages < 2:
        return list(blocks)

    minimum_pages = max(2, threshold * n_pages)
    return [block for block in blocks if counts[key(block)] < minimum_pages]

def debug_draw(path, blocks, page_no, out="debug.png"):
    pdf = pymupdf.open(path)
    page_count = len(pdf)
    if page_count == 0:
        pdf.close()
        raise ValueError("document has no pages")

    if page_no < 1 or page_no > page_count:
        print(f"page {page_no} not in document; drawing page 1 of {page_count}")
        page_no = 1

    page = pdf[page_no - 1]
    w, h = page.rect.width, page.rect.height
    for block in (b for b in blocks if b.page == page_no):
        x0, y0, x1, y1 = block.bbox
        color = (1, 0, 0) if block.kind == "heading" else (0, 0, 1)
        page.draw_rect(pymupdf.Rect(x0*w, y0*h, x1*w, y1*h), color=color, width=1)
    page.get_pixmap(dpi=110).save(out)
import re
from dataclasses import dataclass


# chunking : breaking up the pdf into smallest unit

"""
Chunks is simply a bundle of three things : 
1.Text to read (What the LLM sees)
2.Text to embed(same text plus some contextual prefix)
3.Prevanance ( which boxes and pages it cam from, used only by the citation code)

"""


# - definign the data contracts
@dataclass
class BoundingBox:
    page: int
    coords: tuple[float,float,float,float]

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    section_path: list[int]
    text: str
    full_context_text: str
    bboxes: list[BoundingBox]
    token_count: int

# - heading depth and hierarchy tracker

def get_heading_level(heading_text: str, default_level: int = 1)-> int:
    """

    deduces numbering level from numbering headings

    Ex

    '1. Introduction' -> Level 1
    '1.2 Background' -> Level 2
    
    """

    clean_text = heading_text.strip()
    match = re.match(r"^([A-Z0-9]+(\.[A-Z0-9]+)*)\.?", clean_text)
    if match:
        prefix = match.group(1)
        parts = [p for p in prefix.split(".") if p]
        return len(parts)

    return default_level


#maintaining stack as we stream through the blocks
def update_heading_stack(current_stack: list[str], heading_text: str)->list[str]:
    level = get_heading_level(heading_text)
    clean_heading = heading_text.replace("\n", " ").strip()

    new_stack = current_stack[:level - 1]
    new_stack.append(clean_heading)
    return new_stack

#assemble blocks into chunks 

def rough_token_count(text: str) -> int:
    return int(len(text.split()) * 1.3)

def create_chunk(doc_id: str, section_path: list[str], accumulated_blocks: list, chunk_idx: int) -> Chunk:

    merged_text = "\n\n".join(b.text.strip() for b in accumulated_blocks)

    path_prefix = " > ".join(section_path)
    full_context = f"{path_prefix}: \n{merged_text}" if path_prefix else merged_text

    bboxes = [BoundingBox(
        page=b.page,
        coords=b.bbox
    ) for b in accumulated_blocks]

    chunk_id = f"(doc_id) #chunk-{chunk_idx}"

    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        section_path=list[section_path],
        text=merged_text,
        full_context_text=full_context,
        bboxes=bboxes,
        token_count=rough_token_count(merged_text)
    )

def assemble_chunks(blocks: list, max_tokens: int = 400) -> list[Chunk]:

    chunks = []
    heading_stack : list[str] = []
    current_acc: list = []
    current_tokens = 0
    chunk_counter = 0

    for block in blocks:
        if block.kind == "heading":
            if current_acc:
                doc_id = current_acc[0].doc_id
                chunks.append(create_chunk(doc_id,heading_stack,current_acc,chunk_counter))
                chunk_counter += 1
                current_acc = []
                current_tokens = 0 

            heading_stack = update_heading_stack(heading_stack,block.text)

            continue

        block_tokens = rough_token_count(block.text)

        if (current_tokens + block_tokens > max_tokens) and current_acc:
            doc_id = current_acc[0].doc_id
            chunks.append(create_chunk(doc_id,heading_stack,current_acc,chunk_counter))
            chunk_counter += 1
            current_acc = [block]
            current_tokens = block_tokens
        else:
            current_acc.append(block)
            current_tokens += block_tokens

    if current_acc:
        doc_id = current_acc[0].doc_id
        chunks.append(create_chunk(doc_id,heading_stack,current_acc,chunk_counter))
    
    return chunks

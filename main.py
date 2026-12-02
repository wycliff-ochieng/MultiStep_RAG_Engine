import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.parse import parse_pdf
from src.chunk import BoundingBox, Chunk, assemble_chunks
from src.batch_parse import run_bulk_parse
from database import get_qdrant_client, setup_collection
from indexer import SpecIndexer


def inspect_single_pdf(pdf_path: str):
    """Your current debug code - perfect for inspecting layout extraction."""
    print(f"\n--- INSPECTING: {pdf_path} ---")
    doc_id = Path(pdf_path).stem
    
    # 1. Parse layout
    blocks = parse_pdf(pdf_path, doc_id=doc_id)
    print(f"Extracted {len(blocks)} raw layout blocks.")

    # 2. Assemble chunks
    chunks = assemble_chunks(blocks, max_tokens=350)
    print(f"Generated {len(chunks)} contextual chunks.\n")

    # 3. Inspect sample
    if chunks:
        sample = chunks[min(2, len(chunks)-1)]
        print("--- SAMPLE CHUNK (Index 2) ---")
        print(f"ID:           {sample.chunk_id}")
        print(f"Section Path: {' > '.join(sample.section_path)}")
        print(f"Token Count:  ~{sample.token_count}")
        print(f"BoundingBoxes ({len(sample.bboxes)}): {sample.bboxes}")
        print(f"\nContext Prefix Text:\n{sample.full_context_text[:250]}...")
        print("------------------------------\n")

def run_ingestion(pdf_dir: str = "data/pdf"):
    """Runs the multi-process engine over all PDFs in the directory."""
    print(f"\n--- STARTING BULK INGESTION FROM: {pdf_dir} ---")
    run_bulk_parse(pdf_dir=pdf_dir, timeout_per_doc=60)


def _chunk_from_record(record: dict) -> Chunk:
    bboxes = []
    for box in record.get("bboxes", []):
        bbox = BoundingBox(
            page=box["page"] if "page" in box else box.get("page_number"),
            coords=tuple(box["coords"]),
        )
        # Compatibility with the current indexer's bbox field name.
        bbox.pgae = bbox.page
        bboxes.append(bbox)

    return Chunk(
        chunk_id=record["chunk_id"],
        doc_id=record["doc_id"],
        section_path=list(record.get("section_path", [])),
        text=record["text"],
        full_context_text=record.get("full_context_text", record["text"]),
        bboxes=bboxes,
        token_count=int(record.get("token_count", 0)),
    )


def load_staged_chunks(staged_dir: str = "staged_chunks") -> list[Chunk]:
    """Load chunk records from JSONL files, including legacy concatenated JSON."""
    chunks: list[Chunk] = []
    for path in sorted(Path(staged_dir).glob("*.jsonl")):
        text = path.read_text(encoding="utf-8")
        decoder = json.JSONDecoder()
        position = 0

        while position < len(text):
            while position < len(text) and text[position].isspace():
                position += 1
            if position >= len(text):
                break

            record, position = decoder.raw_decode(text, position)
            chunks.append(_chunk_from_record(record))

    return chunks


def iter_staged_chunk_batches(staged_dir: str, chunk_batch_size: int):
    """Yield chunk batches from staged JSONL files to keep peak RAM bounded."""
    if chunk_batch_size < 1:
        chunk_batch_size = 1

    batch: list[Chunk] = []
    for path in sorted(Path(staged_dir).glob("*.jsonl")):
        text = path.read_text(encoding="utf-8")
        decoder = json.JSONDecoder()
        position = 0

        while position < len(text):
            while position < len(text) and text[position].isspace():
                position += 1
            if position >= len(text):
                break

            record, position = decoder.raw_decode(text, position)
            batch.append(_chunk_from_record(record))

            if len(batch) >= chunk_batch_size:
                yield batch
                batch = []

    if batch:
        yield batch


def run_indexing(staged_dir: str = "staged_chunks", index_batch_size: int = 16):
    """Create or reuse the Qdrant collection and index staged chunks in RAM-safe batches."""
    batch_iter = iter_staged_chunk_batches(staged_dir, index_batch_size)
    first_batch = next(batch_iter, None)
    if not first_batch:
        print(f"No staged chunks found in '{staged_dir}'. Run --ingest first.")
        return

    client = get_qdrant_client()
    setup_collection(client, recreate=False)

    print(f"\n--- Phase 2: Indexing staged chunks into Qdrant (batch={index_batch_size}) ---")
    indexer = SpecIndexer(client=client)

    indexed = 0
    indexer.index_chunk(first_batch, batch_size=index_batch_size)
    indexed += len(first_batch)
    print(f"Indexed so far: {indexed}")

    for batch in batch_iter:
        indexer.index_chunk(batch, batch_size=index_batch_size)
        indexed += len(batch)
        print(f"Indexed so far: {indexed}")

    print(f"Indexing finished. Total indexed: {indexed}")


def main():
    parser = argparse.ArgumentParser(description="Multi-Stage Spec Retrieval Engine")
    
    # Flags to control behavior
    parser.add_argument(
        "--inspect", 
        type=str, 
        help="Path to a single PDF to inspect parsing and chunking (Debug Mode)"
    )
    parser.add_argument(
        "--ingest", 
        action="store_true", 
        help="Run multi-process batch parsing over data/pdf/"
    )
    parser.add_argument(
        "--index", 
        action="store_true", 
        help="Embed and upsert staged JSONL chunks into Qdrant"
    )
    parser.add_argument(
        "--index-batch-size",
        type=int,
        default=16,
        help="Number of chunks to keep in memory per indexing batch (default: 16)",
    )

    args = parser.parse_args()

    if args.inspect:
        inspect_single_pdf(args.inspect)
    elif args.ingest:
        run_ingestion()
    elif args.index:
        run_indexing(index_batch_size=args.index_batch_size)
    else:
        # Default behavior if run with just `python main.py`
        default_sample = "data/pdf/Lesson 01_ Architecture Overview.pdf"
        if Path(default_sample).exists():
            inspect_single_pdf(default_sample)
        else:
            parser.print_help()

if __name__ == "__main__":
    main()
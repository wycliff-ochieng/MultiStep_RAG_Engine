import os
import time
import json
from pathlib import Path
from multiprocessing import get_context
from .parse import parse_pdf
from .chunk import assemble_chunks, Chunk, save_chunks_to_jsonl

OUTPUT_DIR = Path("./staged_chunks")
OUTPUT_DIR.mkdir(exist_ok=True)


def count_jsonl_records(path: Path) -> int:
    """Count JSON objects, including legacy files with no newline separators."""
    text = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    pos = 0
    count = 0

    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text):
            break

        _, pos = decoder.raw_decode(text, pos)
        count += 1

    return count


def parse_and_chunk_worker(pdf_path: str) -> tuple[str, bool, int, str]:
    """
    Executes the complete Phase 1 pipeline for one document:
    PDF -> Layout Blocks -> Spatial Chunks -> JSONL file on disk
    """
    doc_id = Path(pdf_path).stem
    out_file = OUTPUT_DIR / f"{doc_id}.jsonl"

    # Skip if already processed (Idempotency)
    if out_file.exists():
        count = count_jsonl_records(out_file)
        return (doc_id, True, count, "Already processed")

    try:
        # 1. Parse layout
        blocks = parse_pdf(pdf_path, doc_id=doc_id)
        if not blocks:
            return (doc_id, False, 0, "No text blocks extracted")

        # 2. Group into chunks
        chunks = assemble_chunks(blocks, max_tokens=400)
        if not chunks:
            return (doc_id, False, 0, "No chunks generated")

        # 3. Write directly to disk
        save_chunks_to_jsonl(chunks, str(out_file))

        # Return lightweight summary only (Keeps RAM clean)
        return (doc_id, True, len(chunks), "")

    except Exception as e:
        return (doc_id, False, 0, str(e))


def run_bulk_parse(pdf_dir: str, max_workers: int = None, timeout_per_doc: int = 60):
    pdf_paths = [str(p) for p in Path(pdf_dir).glob("**/*.pdf")]
    total_docs = len(pdf_paths)
    print(f"Found {total_docs} PDFs. Starting parallel layout extraction...")

    # Default to available CPU cores
    workers = max_workers or os.cpu_count() or 4
    print(f"Using {workers} parallel CPU workers.")

    # We use 'spawn' to guarantee clean process memory spaces
    ctx = get_context("spawn")
    
    # maxtasksperchild=50 fixes the C-level memory leak problem:
    # After a worker parses 50 PDFs, it is cleanly killed and replaced.
    with ctx.Pool(processes=workers, maxtasksperchild=50) as pool:
        
        start_time = time.time()
        # Submit all parsing jobs asynchronously
        async_results = [
            (path, pool.apply_async(parse_and_chunk_worker, args=(path,)))
            for path in pdf_paths
        ]

        success_count = 0
        failure_count = 0
        total_chunks = 0

        for path, async_res in async_results:
            doc_id = Path(path).stem
            try:
                # Enforce a strict timeout per document
                doc_id, success, chunks, error = async_res.get(timeout=timeout_per_doc)
                
                if success:
                    success_count += 1
                    total_chunks += chunks
                    print(f"[OK] {doc_id} -> {chunks} chunks")
                    
                    # Intuitively: Right here is where you would write these chunks
                    # to a file or stream them (e.g. save to disk), NOT keep them in RAM.
                    
                else:
                    failure_count += 1
                    print(f"[FAILED] {doc_id} -> {error}")

            except TimeoutError:
                failure_count += 1
                print(f"[TIMEOUT] {doc_id} exceeded {timeout_per_doc}s limit. Skipping.")
            except Exception as e:
                # Handles process crashes / segfaults
                failure_count += 1
                print(f"[CRASH] {doc_id} worker crashed: {e}")

        elapsed = time.time() - start_time
        print("\n--- Parsing Complete ---")
        print(f"Processed: {total_docs} files in {elapsed:.1f}s")
        print(f"Success: {success_count} | Failed: {failure_count}")
        print(f"Total Chunks Generated: {total_chunks}")
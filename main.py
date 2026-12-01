from src.parse import parse_pdf
from src.chunk import assemble_chunks

def main():
    print("Hello from retrievalsystem!")


if __name__ == "__main__":
    
    pdf_path = "data/pdf/Lesson 01_ Architecture Overview.pdf"  # Replace with a real PDF path
    doc_id = "TEST-DOC"
    
    # 1. Run your existing parser
    blocks = parse_pdf(pdf_path, doc_id=doc_id)
    print(f"Extracted {len(blocks)} raw blocks.")

    # 2. Assemble into spatial chunks
    chunks = assemble_chunks(blocks, max_tokens=350)
    print(f"Generated {len(chunks)} contextual chunks.\n")

    # 3. Inspect a sample chunk
    if chunks:
        sample = chunks[min(2, len(chunks)-1)]
        print("--- SAMPLE CHUNK ---")
        print(f"ID:           {sample.chunk_id}")
        print(f"Section Path: {' > '.join(sample.section_path)}")
        print(f"Token Count:  ~{sample.token_count}")
        print(f"BoundingBoxes ({len(sample.bboxes)}): {sample.bboxes}")
        print(f"\nContext Prefix Text:\n{sample.full_context_text[:250]}...")
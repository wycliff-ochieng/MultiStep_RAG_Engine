"""


Chunk (from Phase 1)
  │
  ├───► Dense Model (BGE-small) ────► [0.012, -0.045, ...] (384 floats) ────────┐
  │                                                                              │
  ├───► Sparse Model (SPLADE)    ────► indices: [102, 591], values: [0.8, 1.4] ───┼──► Qdrant PointStruct
  │                                                                              │
  └───► Metadata Extraction      ────► Payload: { text, doc_id, bboxes, ... } ──┘



"""



import uuid
from typing import Iterable
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector

from chunk import Chunk
from database import COLLECTION_NAME, DENSE_DIM, DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME

class SpecIndexer:
    def __init__(self,client: QdrantClient):
        self.client = client

        print("Load Dense Embedding Model (BAAI/bge-small-en-v1.5)")
        self.dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")

        print("Loading Sparse Embedding model ()")
        self.sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

    def _chunk_to_payload(self, chunk: Chunk)-> dict:
        """

        Serialize dataclasses into json-compatible dictionaries for Qdrant dictionaries
        """
        return {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "section_path": chunk.section_path,
            "text" : chunk.text,
            "token_count" : chunk.token_count,
            "bboxes" : [
                {"page": b.pgae , "coords": list(b.coords)} for b in chunk.bboxes
            ]
        }

    def index_chunk(self, chunks: list[Chunk], batch_size: int = 64):

        if not chunks:
            return

        total_chunks = len(chunks)
        print(f"Indexing {total_chunks} chunks into '{COLLECTION_NAME}'")

        for i in range(0, total_chunks, batch_size):
            batch = chunks[i : i + batch_size]

            #extract texts to embed
            texts_to_embed = [c.full_context_text for c in batch]

            #compute dense embeddings ( list of numpy arrays)
            dense_embeddings = list(self.dense_model.embed(texts_to_embed))

            #compute sparse embeddings( SPLADE indices and arrays)
            sparse_embeddings = list(self.sparse_model.embed(texts_to_embed))

            #construct QDrant points
            points = []
            for chunk,dense_vec,sparse_vec in zip(batch, dense_embeddings, sparse_embeddings):
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS,chunk.chunk_id))

                point = PointStruct(
                    id=point_id,
                    vector={
                        DENSE_VECTOR_NAME: dense_vec.tolist(),
                        SPARSE_VECTOR_NAME:SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },

                    payload = self._chunk_to_payload(chunk)
                )
                points.append(point)

            self.client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            print(f"Indexed batch {i // batch_size + 1} / {(total_chunks + batch_size-1)}")
        print(" Indexing Complete...")
    
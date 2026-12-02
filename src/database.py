from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams,Distance,SparseVectorParams,SparseIndexParams


COLLECTION_NAME = "technical_specs"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_DIM = 384


def get_qdrant_client(host: str = "localhost", port: int = 6333)->QdrantClient:
    return QdrantClient(host=host,port=port)

def setup_collection(client: QdrantClient, collection_name: str = COLLECTION_NAME, recreate: bool = False):

    exists = client.collection_exists(collection_name)

    if exists and recreate :
        print(f"Collection '{collection_name}' exists. Deleting...")
    
        client.delete_Collection(collection_name)

        exists = False
        
    if not exists:
        client.create_collection(
            collection_name=collection_name,

            vectors_config = {
                DENSE_VECTOR_NAME : VectorParams(
                    size=DENSE_DIM,
                    distance=Distance.COSINE
                )
            }, 
            sparse_vectors_config = {
                SPARSE_VECTOR_NAME : SparseVectorParams(
                    index=SparseIndexParams(
                        on_disk= False
                    )
                )
            }
        )

        print("Collection created successfully")

    else:
        print(f"Collection '{collection_name}' already exists")

if __name__ == "__main__":
    client = get_qdrant_client()
    setup_collection(client,recreate=True)

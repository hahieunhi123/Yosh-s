import chromadb
import numpy as np
from typing import List, Dict, Any

class TasteGraph:
    def __init__(self, db_path: str = "./niva_db"):
        """
        Initializes the ChromaDB client and collection.
        """
        self.client = chromadb.PersistentClient(path=db_path)
        # Using l2 distance by default which works well for CLIP embeddings similarity
        self.collection = self.client.get_or_create_collection(name="aesthetic_catalog", metadata={"hnsw:space": "cosine"})

    def add_items(self, ids: List[str], embeddings: np.ndarray, metadatas: List[Dict[str, Any]]):
        """
        Adds multiple items to the vector database.
        """
        # Ensure embeddings is a list of lists for Chroma
        if isinstance(embeddings, np.ndarray):
            embeddings_list = embeddings.tolist()
        else:
            embeddings_list = embeddings

        self.collection.upsert(
            ids=ids,
            embeddings=embeddings_list,
            metadatas=metadatas
        )

    def query(self, query_embedding: np.ndarray, n_results: int = 5) -> Dict[str, Any]:
        """
        Queries the database for similar items.
        """
        if isinstance(query_embedding, np.ndarray):
            query_list = query_embedding.tolist()
        else:
            query_list = query_embedding

        # Chroma expects a list of query embeddings
        results = self.collection.query(
            query_embeddings=[query_list],
            n_results=n_results
        )
        return results

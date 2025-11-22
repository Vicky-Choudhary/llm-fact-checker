import os
import csv
from typing import List, Dict, Any
import numpy as np


class SimpleEmbeddingStore:
    """
    Simple in-memory embedding store for small datasets.
    Loads trusted facts from CSV and stores embeddings in memory.
    """

    def __init__(self, csv_path: str = None, embedding_dims: int = 1536):
        """
        Initializes the simple store by loading facts from CSV.
        """
        if csv_path is None:
            # Default to trusted_facts.csv in data directory
            csv_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)), "data", "trusted_facts.csv"
            )
        
        self.csv_path = csv_path
        self.embedding_dims = embedding_dims
        self.facts: List[Dict[str, Any]] = []
        self.embeddings: List[List[float]] = []
        
        # Load facts from CSV if file exists
        if os.path.exists(csv_path):
            self._load_facts_from_csv(csv_path)
        else:
            print(f"Warning: CSV file not found at {csv_path}. Starting with empty store.")

    def _load_facts_from_csv(self, csv_path: str):
        """Load facts from CSV file."""
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.facts.append({
                        "id": row.get("id", f"fact_{len(self.facts)}"),
                        "text": row.get("text", ""),
                        "doc_name": row.get("doc_name", "trusted_facts"),
                        "userid": row.get("userid", "global"),
                    })
        except Exception as e:
            print(f"Error loading CSV: {e}")

    async def create_index(self):
        """No-op for simple store (data is loaded from CSV)."""
        print(f"Simple store initialized with {len(self.facts)} facts from CSV.")

    async def store_embedding(
        self,
        text: str,
        embedding: List[float],
        userid: str,
        doc_name: str,
        file_url: str | None = None,
    ) -> Dict[str, Any]:
        """
        Stores a document with its text and embedding in memory.
        """
        fact_id = f"fact_{len(self.facts)}"
        self.facts.append({
            "id": fact_id,
            "text": text,
            "doc_name": doc_name,
            "userid": userid,
            "file_url": file_url,
        })
        self.embeddings.append(embedding)
        return {"id": fact_id, "result": "created"}

    async def search_similar(
        self,
        query_embedding: List[float],
        top_k: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Simple cosine similarity search in memory.
        Returns empty list if no embeddings are stored yet.
        """
        if not self.embeddings or len(self.embeddings) == 0:
            
            return []

        query_vec = np.array(query_embedding)
        embeddings_matrix = np.array(self.embeddings)


        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return []
        
        norms = np.linalg.norm(embeddings_matrix, axis=1)
        norms[norms == 0] = 1  
    
        similarities = np.dot(embeddings_matrix, query_vec) / (norms * query_norm)
        
        # Get top_k indices
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            if similarities[idx] > 0:  
                results.append({
                    "id": self.facts[idx]["id"],
                    "text": self.facts[idx]["text"],
                    "userid": self.facts[idx].get("userid", "global"),
                    "doc_name": self.facts[idx].get("doc_name", "trusted_facts"),
                    "file_url": self.facts[idx].get("file_url"),
                    "score": float(similarities[idx]),
                })
        
        return results


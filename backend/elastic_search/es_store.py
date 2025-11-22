import os
from typing import List, Dict, Any
from elastic_search import AsyncElasticsearch

class ElasticsearchEmbeddingStore:
    """
    Asynchronous client for storing embeddings in Elasticsearch.
    """

    def __init__(self, es_endpoint: str, index_name: str, embedding_dims: int):
        """
        Initializes the Elasticsearch client and ensures the index is created.
        """
        if AsyncElasticsearch is None:
            raise ImportError(
                "Elasticsearch package is not installed. "
                "Install it with: pip install elasticsearch "
                "Or use the simple in-memory store by not setting ELASTIC_SEARCH_ENDPOINT."
            )
        
        if not es_endpoint:
            raise ValueError(
                "ES_ENDPOINT is required. Please set the ELASTIC_SEARCH_ENDPOINT environment variable."
            )
        
        
        if not isinstance(es_endpoint, str) or not es_endpoint.strip():
            raise ValueError(
                f"ES_ENDPOINT must be a non-empty string. Got: {type(es_endpoint).__name__}"
            )
        
        
        username = os.getenv("ELASTIC_SEARCH_USERNAME")
        password = os.getenv("ELASTIC_SEARCH_PASSWORD")
        
        es_kwargs = {
            "hosts": [es_endpoint],
            "verify_certs": False,  
        }
        
        
        if username and password:
            es_kwargs["basic_auth"] = (username, password)
        
        self.es = AsyncElasticsearch(**es_kwargs)
        self.index_name = index_name
        self.embedding_dims = embedding_dims

    async def create_index(self):
        """
        Creates an Elasticsearch index with mapping for embeddings.
        """
        mapping = {
            "mappings": {
                "properties": {
                    "text": {"type": "text"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": int(self.embedding_dims),
                    },
                    "userid": {"type": "text", "analyzer": "standard"},
                    "doc_name": {"type": "text", "analyzer": "standard"},
                    "file_url": {"type": "keyword"},
                }
            }
        }

        exists = await self.es.indices.exists(index=self.index_name)
        if not exists:
            await self.es.indices.create(index=self.index_name, body=mapping)
            print(f"Index '{self.index_name}' created successfully.")
        else:
            print(f"Index '{self.index_name}' already exists.")

    async def store_embedding(
        self,
        text: str,
        embedding: List[float],
        userid: str,
        doc_name: str,
        file_url: str | None = None,
    ) -> Dict[str, Any]:
        """
        Stores a document with its text, embedding, userid, and doc_name.
        """
        doc = {
            "text": text,
            "embedding": embedding,
            "userid": userid,
            "doc_name": doc_name,
            "file_url": file_url,
        }
        response = await self.es.index(index=self.index_name, document=doc)
        return response

    async def search_similar(
        self,
        query_embedding: List[float],
        top_k: int = 7,
    ) -> List[Dict[str, Any]]:
        """
        Pure similarity search in Elasticsearch (no userid/doc_name filters).
        """
        query = {
            "size": top_k,
            "query": {
                "script_score": {
                    "query": {"match_all": {}},
                    "script": {
                        "source": """
                            cosineSimilarity(params.query_vector, 'embedding') + 1.0
                        """,
                        "params": {"query_vector": query_embedding},
                    },
                }
            },
        }

        response = await self.es.search(index=self.index_name, body=query)
        hits = response["hits"]["hits"]

        results: List[Dict[str, Any]] = []
        for hit in hits:
            source = hit["_source"]
            results.append(
                {
                    "id": hit["_id"], 
                    "text": source.get("text"),
                    "userid": source.get("userid"),
                    "doc_name": source.get("doc_name"),
                    "file_url": source.get("file_url"),
                    "score": hit["_score"],
                }
            )

        return results

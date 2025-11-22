import asyncio
import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from backend.config.setting import settings
from backend.openai.azure_openai_chat import AsyncOpenAIEmbeddingClient

if settings.ES_ENDPOINT:
    from backend.elastic_search.es_store import ElasticsearchEmbeddingStore
    es_store = ElasticsearchEmbeddingStore(
        es_endpoint=settings.ES_ENDPOINT,
        index_name=settings.ES_INDEX_NAME,
        embedding_dims=settings.ES_EMBED_DIM,
    )
    print("Using Elasticsearch for indexing.")
else:
    from backend.elastic_search.simple_store import SimpleEmbeddingStore
    es_store = SimpleEmbeddingStore(embedding_dims=settings.ES_EMBED_DIM)
    print("Using simple in-memory store for indexing.")


DATA_PATH = os.path.join("backend", "data", "trusted_facts.csv")


async def main():
    await es_store.create_index()

    embed_client = AsyncOpenAIEmbeddingClient(
        api_key_1=settings.AZURE_OPENAI_EMBED_API_KEY,
        endpoint_1=settings.AZURE_OPENAI_EMBED_ENDPOINT,
        deployment_name=settings.AZURE_OPENAI_EMBED_DEPLOYMENT,
    )

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row["text"]
            userid = row.get("userid", "global")
            doc_name = row.get("doc_name", row.get("id", "trusted_fact"))

            embedding = await embed_client.get_embeddings_1(text)
            await es_store.store_embedding(
                text=text,
                embedding=embedding,
                userid=userid,
                doc_name=doc_name,
            )
            print(f"Indexed fact: {doc_name}")

    print("Finished indexing trusted facts.")


if __name__ == "__main__":
    asyncio.run(main())

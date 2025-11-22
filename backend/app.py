import asyncio
from fastapi import FastAPI
from pydantic import BaseModel

from config.setting import settings
from openai.azure_openai_chat import  AsyncOpenAIClient, AsyncOpenAIEmbeddingClient
from fact_checker.pipeline import FactCheckerPipeline


use_elasticsearch = (
    settings.ES_ENDPOINT 
    and settings.ES_ENDPOINT.strip() 
    and not settings.ES_ENDPOINT.startswith("https://your-")
    and not settings.ES_ENDPOINT.startswith("http://your-")
    and "your-elasticsearch" not in settings.ES_ENDPOINT.lower()
    and "placeholder" not in settings.ES_ENDPOINT.lower()
    and settings.ES_ENDPOINT != "https://your-elasticsearch-endpoint:9200"
)

if use_elasticsearch:
    try:
        from elastic_search.es_store import ElasticsearchEmbeddingStore
        es_store = ElasticsearchEmbeddingStore(
            es_endpoint=settings.ES_ENDPOINT,
            index_name=settings.ES_INDEX_NAME,
            embedding_dims=settings.ES_EMBED_DIM,
        )
        print("Using Elasticsearch for evidence storage.")
    except (ImportError, ValueError) as e:
        print(f"Warning: Could not initialize Elasticsearch: {e}")
        print("Falling back to simple in-memory store.")
        from elastic_search.simple_store import SimpleEmbeddingStore
        es_store = SimpleEmbeddingStore(embedding_dims=settings.ES_EMBED_DIM)
else:
    from elastic_search.simple_store import SimpleEmbeddingStore
    es_store = SimpleEmbeddingStore(embedding_dims=settings.ES_EMBED_DIM)
    print("Using simple in-memory store for evidence (Elasticsearch not configured).")

app = FastAPI(title="LLM Fact Checker")


if not settings.AZURE_OPENAI_CHAT_API_KEY:
    raise ValueError("AZURE_OPENAI_CHAT_API_KEY is required. Please set it in your .env file.")
if not settings.AZURE_OPENAI_CHAT_ENDPOINT:
    raise ValueError("AZURE_OPENAI_CHAT_ENDPOINT is required. Please set it in your .env file.")
if not settings.AZURE_OPENAI_EMBED_API_KEY:
    raise ValueError("AZURE_OPENAI_EMBED_API_KEY is required. Please set it in your .env file.")
if not settings.AZURE_OPENAI_EMBED_ENDPOINT:
    raise ValueError("AZURE_OPENAI_EMBED_ENDPOINT is required. Please set it in your .env file.")

chat_client = AsyncOpenAIClient(
    api_key=settings.AZURE_OPENAI_CHAT_API_KEY,
    endpoint=settings.AZURE_OPENAI_CHAT_ENDPOINT,
    deployment_name=settings.AZURE_OPENAI_CHAT_DEPLOYMENT,
)

embed_client = AsyncOpenAIEmbeddingClient(
    api_key_1=settings.AZURE_OPENAI_EMBED_API_KEY,
    endpoint_1=settings.AZURE_OPENAI_EMBED_ENDPOINT,
    deployment_name=settings.AZURE_OPENAI_EMBED_DEPLOYMENT,
)

fact_checker = FactCheckerPipeline(
    chat_client=chat_client,
    embed_client=embed_client,
    es_store=es_store,
)


class FactCheckRequest(BaseModel):
    text: str


@app.on_event("startup")
async def startup_event():
    # Ensure index exists
    await es_store.create_index()


@app.post("/api/fact-check")
async def fact_check(request: FactCheckRequest):
    """
    Input: { "text": "The Indian government has announced free electricity..." }
    Output: {
       "input_text": "...",
       "verdict": "Likely False",
       "claims": [
           {
             "claim": "...",
             "verdict": "...",
             "evidence": ["..."],
             "reasoning": "..."
           }
       ]
    }
    """
    result = await fact_checker.check_text(request.text)
    return result

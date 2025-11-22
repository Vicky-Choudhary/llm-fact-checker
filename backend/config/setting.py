import os
from dotenv import load_dotenv

# Load environment variables from .env file if it exists
load_dotenv()


class Settings:
    # Azure chat
    AZURE_OPENAI_CHAT_API_KEY = os.getenv("AZURE_OPENAI_CHAT_API_KEY")
    AZURE_OPENAI_CHAT_ENDPOINT = os.getenv("AZURE_OPENAI_CHAT_ENDPOINT")
    AZURE_OPENAI_CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")

    # Azure embeddings
    AZURE_OPENAI_EMBED_API_KEY = os.getenv("AZURE_OPENAI_EMBED_API_KEY")
    AZURE_OPENAI_EMBED_ENDPOINT = os.getenv("AZURE_OPENAI_EMBED_ENDPOINT")
    AZURE_OPENAI_EMBED_DEPLOYMENT = os.getenv("AZURE_OPENAI_EMBED_DEPLOYMENT")

    # Elasticsearch
    ES_ENDPOINT = os.getenv("ELASTIC_SEARCH_ENDPOINT")
    ES_INDEX_NAME = os.getenv("FACT_CHECK_INDEX_NAME", "trusted_facts_index")
    ES_EMBED_DIM = int(os.getenv("FACT_CHECK_EMBED_DIM", "1536"))
    
    @classmethod
    def validate(cls):
        """Validate that required environment variables are set."""
        missing = []
        if not cls.ES_ENDPOINT:
            missing.append("ELASTIC_SEARCH_ENDPOINT")
        if not cls.AZURE_OPENAI_CHAT_API_KEY:
            missing.append("AZURE_OPENAI_CHAT_API_KEY")
        if not cls.AZURE_OPENAI_CHAT_ENDPOINT:
            missing.append("AZURE_OPENAI_CHAT_ENDPOINT")
        if not cls.AZURE_OPENAI_EMBED_API_KEY:
            missing.append("AZURE_OPENAI_EMBED_API_KEY")
        if not cls.AZURE_OPENAI_EMBED_ENDPOINT:
            missing.append("AZURE_OPENAI_EMBED_ENDPOINT")
        
        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}. "
                "Please set them in your .env file or environment."
            )


settings = Settings()

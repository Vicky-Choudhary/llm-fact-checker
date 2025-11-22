import aiohttp
from typing import Any, Dict, List, Optional


class AsyncOpenAIClient:
    def __init__(
        self,
        api_key: str,
        endpoint: str,
        deployment_name: str,
        api_version: str = "2024-12-01-preview",
    ):
        """
        Azure OpenAI Async Client for chat completions.
        endpoint: e.g. "https://<resource-name>.openai.azure.com/"
        """
      

        self.api_key = api_key
        self.endpoint = endpoint
        self.deployment_name = deployment_name
        self.api_version = api_version
        self.headers = {
            "Content-Type": "application/json",
            "api-key": self.api_key,
        }

    async def generate_response(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Sends a chat completion request to Azure OpenAI.
        """
        url = (
            f"{self.endpoint}openai/deployments/"
            f"{self.deployment_name}/chat/completions?api-version={self.api_version}"
        )

        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "You are an AI assistant that helps people find accurate, "
                                "helpful, and responsible information. You must respond "
                                "clearly, concisely, and respectfully.\n\n"
                                "In guardrail break scenarios—such as when the query involves "
                                "unsafe, harmful, unethical, illegal, or policy-violating content—"
                                "refuse and offer safer alternative guidance."
                            ),
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        }
                    ],
                },
            ],
            "temperature": temperature,
            "top_p": 0.95,
            "max_tokens": max_tokens,
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=self.headers) as response:
                data = await response.json()
                if response.status != 200:
                    raise RuntimeError(f"Azure OpenAI error {response.status}: {data}")
                return data

    async def generate_text(
        self,
        prompt: str,
        max_tokens: int = 1000,
        temperature: float = 0.0,
    ) -> str:
        """
        Helper: returns just the assistant text from the response.
        """
        resp = await self.generate_response(prompt, max_tokens, temperature)

        # Handle both "content":[{"text": ...}] and simple "content": "..."
        try:
            content = resp["choices"][0]["message"]["content"]
            if isinstance(content, list):
                return content[0]["text"]
            return content
        except Exception:
            return str(resp)


class AsyncOpenAIEmbeddingClient:
    def __init__(self, api_key_1, endpoint_1 , deployment_name, api_version="2023-05-15"):
        """
        Initializes the Azure OpenAI Async Client for Embeddings.
       
        Args:
            api_key (str): Your Azure API key.
            endpoint (str): Azure OpenAI endpoint URL.
            deployment_name (str): Name of the embedding model deployment in Azure.
            api_version (str): API version to use.
        """
       
       
        self.api_key_1 = api_key_1
        self.endpoint_1 = endpoint_1
        self.deployment_name = deployment_name
        self.api_version = api_version
        self.headers_1 = {
            "Content-Type": "application/json",
            "api-key": self.api_key_1,
        }
       
    async def get_embeddings(self, input_text):
        """
        Sends a request to get text embeddings from Azure OpenAI.
 
        Args:
            input_text (str): The text for which embeddings are generated.
 
        Returns:
            dict: Embedding response from the model.
        """
        url = f"{self.endpoint_1}openai/deployments/{self.deployment_name}/embeddings?api-version={self.api_version}"
        payload = {
            "input": input_text,
        }
        # print(len(input_text))
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=payload, headers=self.headers_1) as response:
                if response.status == 200:
                    response_data = await response.json()
                    embeddings = response_data.get("data", [{}])[0].get("embedding", [])
                   
                    return embeddings
                else:
                    return {"error": f"Failed with status code {response.status}"}
    
    async def get_embeddings_1(self, input_text):
        """
        Alias for get_embeddings method for compatibility.
        """
        return await self.get_embeddings(input_text)
    
    async def get_list_embedding(self, list_data):
        list_embedding = []
        for text in  list_data:
            emd = await self.get_embeddings(text)
            list_embedding.append(emd)
        
        return list_embedding
    
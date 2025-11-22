import json
from typing import Dict, Any, List
import numpy as np
from typing import Protocol
from openai.azure_openai_chat import AsyncOpenAIClient, AsyncOpenAIEmbeddingClient
from fact_checker.claim_extractor import extract_claims


class EmbeddingStore(Protocol):
    """Protocol for embedding stores (works with both Elasticsearch and Simple store)."""
    async def create_index(self) -> None: ...
    async def search_similar(self, query_embedding: list[float], top_k: int) -> list[dict]: ...
    async def store_embedding(self, text: str, embedding: list[float], userid: str, doc_name: str, file_url: str | None = None) -> dict: ...


class FactCheckerPipeline:
    def __init__(
        self,
        chat_client: AsyncOpenAIClient,
        embed_client: AsyncOpenAIEmbeddingClient,
        es_store: EmbeddingStore,  
    ):
        self.chat_client = chat_client
        self.embed_client = embed_client
        self.es_store = es_store

    async def _retrieve_evidence(
        self, claim: str, top_k: int = 5
    ) -> List[Dict[str, Any]]:
        embedding = await self.embed_client.get_embeddings_1(claim)
        results = await self.es_store.search_similar(embedding, top_k=top_k)

        evidence: List[Dict[str, Any]] = []
        for r in results:
            evidence.append(
                {
                    "id": r["id"],
                    "text": r["text"],
                    "source": r.get("doc_name", "trusted_facts"),
                    "similarity": r["score"],
                }
            )
        return evidence

    async def _llm_compare(
        self, claim: str, evidence: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        LLM compares claim vs evidence and outputs structured JSON.
        """
        evidence_lines = [
            f"[{e['id']}] {e['text']} (source: {e['source']}, similarity={e['similarity']:.3f})"
            for e in evidence
        ]
        joined_evidence = "\n".join(evidence_lines) if evidence_lines else "No evidence."

        prompt = f"""
You are a fact-checking assistant.

You will receive:
- a CLAIM
- a list of FACTS from trusted government/official sources

Compare the claim against the facts and decide:
- "True" or "Likely True"
- "False" or "Likely False"
- "Unverifiable" (cannot be confirmed or denied from evidence)

Be conservative: if evidence is weak or missing, choose "Unverifiable".
Do NOT invent new facts.

Return STRICT JSON with keys:
- "verdict": string
- "evidence": list of evidence IDs you relied on (e.g. ["abc123", "def456"])
- "reasoning": short explanation (2–4 sentences)

CLAIM:
\"\"\"{claim}\"\"\"

FACTS:
{joined_evidence}

Return ONLY the JSON object, nothing else.
        """.strip()

        raw = await self.chat_client.generate_text(prompt, max_tokens=400)

        json_str = raw.strip()
        if json_str.startswith("```"):
            # strip ```json ... ```
            json_str = json_str.strip("`")
            if json_str.lower().startswith("json"):
                json_str = json_str[4:]

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError:
            parsed = {
                "verdict": "Unverifiable",
                "evidence": [],
                "reasoning": f"Could not parse model output as JSON. Raw output: {raw}",
            }

        return parsed

    async def check_text(self, text: str) -> Dict[str, Any]:
        """
        Full pipeline:
        1) Extract claims
        2) For each claim: retrieve ES evidence + ask LLM
        3) Return combined result for API / frontend
        """
        claims = extract_claims(text)
        results: List[Dict[str, Any]] = []

        for claim in claims:
            evidence = await self._retrieve_evidence(claim, top_k=5)
            verdict_obj = await self._llm_compare(claim, evidence)

            id_to_text = {e["id"]: e["text"] for e in evidence}
            evidence_texts = [
                id_to_text[eid]
                for eid in verdict_obj.get("evidence", [])
                if eid in id_to_text
            ]

            results.append(
                {
                    "claim": claim,
                    "verdict": verdict_obj.get("verdict", "Unverifiable"),
                    "evidence": evidence_texts,
                    "reasoning": verdict_obj.get(
                        "reasoning", "No reasoning provided by model."
                    ),
                }
            )

        # If there is only one claim you can also expose top-level verdict like assignment wants
        overall_verdict = (
            results[0]["verdict"] if len(results) == 1 else "Mixed (multiple claims)"
        )

        return {
            "input_text": text,
            "verdict": overall_verdict,
            "claims": results,
        }

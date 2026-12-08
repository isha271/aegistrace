"""Optional OpenAI-compatible LLM generator with zero-dependency HTTP client."""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass

from aegistrace.retrieval.hybrid import RankedChunk
from aegistrace.verification.faithfulness import ExtractiveGroundedGenerator


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for an OpenAI-compatible chat completions endpoint."""

    base_url: str = os.getenv("AEGISTRACE_LLM_BASE_URL", "https://api.openai.com/v1")
    api_key: str = os.getenv("AEGISTRACE_LLM_API_KEY", "")
    model: str = os.getenv("AEGISTRACE_LLM_MODEL", "gpt-4o-mini")
    timeout_s: float = 12.0


class OpenAICompatibleGenerator:
    """Calls any OpenAI-compatible endpoint (OpenAI, Groq, vLLM, Ollama) using redacted evidence.

    Falls back cleanly to ``ExtractiveGroundedGenerator`` when no API key is configured
    or if the remote endpoint is unreachable.
    """

    def __init__(self, config: LLMConfig | None = None) -> None:
        self._cfg = config or LLMConfig()
        self._fallback = ExtractiveGroundedGenerator()

    def generate(self, query: str, evidence: list[RankedChunk]) -> str:
        if not evidence or not self._cfg.api_key:
            return self._fallback.generate(query, evidence)

        context_block = "\n".join(f"[{r.chunk.chunk_id}] {r.chunk.text}" for r in evidence)
        payload = {
            "model": self._cfg.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a zero-trust enterprise assistant. Answer ONLY using the provided "
                        "evidence chunks. Cite every sentence with its exact [chunk_id]. Preserve all "
                        "redacted PII tokens such as [SSN_...] verbatim."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Evidence:\n{context_block}\n\nQuestion: {query}",
                },
            ],
        }

        req = urllib.request.Request(
            url=f"{self._cfg.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._cfg.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._cfg.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return str(body["choices"][0]["message"]["content"]).strip()
        except Exception:
            return self._fallback.generate(query, evidence)

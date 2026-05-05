"""Thin LLM client wrapper used by the extractor, compressor, and embedder."""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

try:
    import openai

    _HAS_OPENAI = True
except ImportError:
    _HAS_OPENAI = False

try:
    import tiktoken

    _HAS_TIKTOKEN = True
except ImportError:
    _HAS_TIKTOKEN = False


class LLMClient:
    """Wraps OpenAI chat + embedding calls with a local fallback for testing."""

    def __init__(
        self,
        chat_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        api_key: str | None = None,
    ):
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self._api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self._client: Any = None
        if _HAS_OPENAI and self._api_key:
            self._client = openai.OpenAI(api_key=self._api_key)

    # ------------------------------------------------------------------
    # Chat completion
    # ------------------------------------------------------------------

    def chat(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        """Return the assistant message content."""
        if self._client is not None:
            resp = self._client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        # Local fallback: echo the user prompt (for offline testing)
        return user

    def chat_json(
        self,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> dict:
        """Chat and parse the result as JSON."""
        raw = self.chat(system, user, temperature, max_tokens)
        # Strip markdown fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
        if raw.endswith("```"):
            raw = raw.rsplit("```", 1)[0]
        raw = raw.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a batch of texts."""
        if self._client is not None:
            resp = self._client.embeddings.create(
                model=self.embedding_model,
                input=texts,
            )
            return [d.embedding for d in resp.data]
        # Local fallback: deterministic pseudo-embeddings for testing
        rng = np.random.RandomState(42)
        dim = 256
        vecs = []
        for t in texts:
            seed = sum(ord(c) for c in t) % (2**31)
            rng.seed(seed)
            v = rng.randn(dim).astype(float)
            v /= np.linalg.norm(v) + 1e-9
            vecs.append(v.tolist())
        return vecs

    # ------------------------------------------------------------------
    # Token counting
    # ------------------------------------------------------------------

    @staticmethod
    def count_tokens(text: str, model: str = "gpt-4o") -> int:
        if _HAS_TIKTOKEN:
            try:
                enc = tiktoken.encoding_for_model(model)
                return len(enc.encode(text))
            except Exception:
                pass
        # Rough fallback: ~4 chars per token
        return max(len(text) // 4, 0)
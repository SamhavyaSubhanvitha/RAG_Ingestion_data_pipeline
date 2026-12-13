"""Thin wrapper around the google-genai SDK: embeddings + generation with free-tier-safe retries."""
from __future__ import annotations

import logging
import re
import time
from typing import Callable, Iterator, Optional

import numpy as np
from google import genai
from google.genai import errors, types

from .config import Settings

log = logging.getLogger(__name__)

_RETRY_HINT = re.compile(r"retry(?:\s+in|Delay\W+)\s*([\d.]+)\s*s", re.IGNORECASE)


class GeminiClient:
    def __init__(self, settings: Settings):
        if not settings.api_key:
            raise ValueError("GEMINI_API_KEY is missing. Put it in .env or enter it in the UI.")
        self.s = settings
        self.dim = settings.embed_dim
        self.client = genai.Client(api_key=settings.api_key)
        self._last_embed_call = 0.0

    # ------------------------------------------------------------------ retry helpers
    @staticmethod
    def _retryable(exc: Exception) -> bool:
        return getattr(exc, "code", None) in (429, 500, 503, 504)

    @staticmethod
    def _server_delay(exc: Exception) -> Optional[float]:
        m = _RETRY_HINT.search(str(exc))
        return float(m.group(1)) + 1.0 if m else None

    def _call(self, fn: Callable):
        delay = 2.0
        for attempt in range(self.s.max_retries):
            try:
                return fn()
            except errors.APIError as e:
                if not self._retryable(e) or attempt == self.s.max_retries - 1:
                    raise
                wait = self._server_delay(e) or delay
                log.warning("Gemini API %s - retrying in %.1fs (attempt %d)", e.code, wait, attempt + 1)
                time.sleep(wait)
                delay = min(delay * 2, 60)

    # ------------------------------------------------------------------ embeddings
    def embed(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        progress: Optional[Callable[[int, int], None]] = None,
    ) -> np.ndarray:
        """Return L2-normalised float32 embeddings, shape (len(texts), dim).

        task_type: RETRIEVAL_DOCUMENT | RETRIEVAL_QUERY | SEMANTIC_SIMILARITY
        """
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        vectors: list[list[float]] = []
        bs = self.s.embed_batch_size
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            wait = self.s.embed_min_interval - (time.monotonic() - self._last_embed_call)
            if wait > 0:
                time.sleep(wait)
            resp = self._call(
                lambda b=batch: self.client.models.embed_content(
                    model=self.s.embed_model,
                    contents=b,
                    config=types.EmbedContentConfig(
                        task_type=task_type, output_dimensionality=self.dim
                    ),
                )
            )
            self._last_embed_call = time.monotonic()
            vectors.extend(e.values for e in resp.embeddings)
            if progress:
                progress(min(i + bs, len(texts)), len(texts))

        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms  # truncated MRL embeddings must be re-normalised

    # ------------------------------------------------------------------ generation
    def _gen_config(self, system: Optional[str], temperature: float):
        return types.GenerateContentConfig(system_instruction=system, temperature=temperature)

    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.0) -> str:
        resp = self._call(
            lambda: self.client.models.generate_content(
                model=self.s.gen_model, contents=prompt, config=self._gen_config(system, temperature)
            )
        )
        return (resp.text or "").strip()

    def generate_stream(
        self, prompt: str, system: Optional[str] = None, temperature: float = 0.2
    ) -> Iterator[str]:
        delay = 2.0
        for attempt in range(self.s.max_retries):
            started = False
            try:
                stream = self.client.models.generate_content_stream(
                    model=self.s.gen_model, contents=prompt, config=self._gen_config(system, temperature)
                )
                for chunk in stream:
                    if chunk.text:
                        started = True
                        yield chunk.text
                return
            except errors.APIError as e:
                if started or not self._retryable(e) or attempt == self.s.max_retries - 1:
                    raise
                wait = self._server_delay(e) or delay
                log.warning("Gemini API %s - retrying in %.1fs", e.code, wait)
                time.sleep(wait)
                delay = min(delay * 2, 60)

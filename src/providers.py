"""
Provider abstraction for embedding and reranking.
"""

import os
import json
import time
import urllib.request
import urllib.error
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class Provider(ABC):
    """Base class — all providers implement these methods."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts. Returns list of vectors."""
        pass

    @abstractmethod
    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        """Rerank docs for query. Returns list of dicts with index and score."""
        pass

    @abstractmethod
    def is_available(self) -> bool:
        """Can this provider operate right now?"""
        pass

    @abstractmethod
    def name(self) -> str:
        """Human-readable provider name."""
        pass

    def fingerprint(self) -> str:
        """Identity of the embedding function, for content-addressed caching.

        ``name()`` is a class-level label: two NaN requests to different models
        still say "nan". A cache keyed by that serves one model's vectors for
        another, which is a wrong answer, not a slow one. Providers whose vector
        space depends on configuration (model id, endpoint) must override this
        to include everything that changes the vectors. The default preserves
        the historical ``name()`` key for providers that have no such knobs.
        """
        return self.name()


class NaNProvider(Provider):
    """
    Default: NaN.builders embeddings + reranking (GRATIS, unlimited).
    Uses qwen3-embedding (4096 dims) and rerank (Qwen3-Reranker-8B).
    """

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.environ.get("NAN_API_KEY")
        self.base_url = os.environ.get("NAN_BASE_URL", "https://api.nan.builders/v1").rstrip("/")
        self.embed_model = os.environ.get("NAN_EMBED_MODEL", "qwen3-embedding")
        self.rerank_model = os.environ.get("NAN_RERANK_MODEL", "rerank")
        self.timeout = float(os.environ.get("NAN_TIMEOUT", "30"))
        self.max_retries = int(os.environ.get("NAN_MAX_RETRIES", "2"))
        self.max_retry_wait = float(os.environ.get("NAN_MAX_RETRY_WAIT", "5"))

    def _request(self, method: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key:
            raise ValueError("NAN_API_KEY is not set")

        url = f"{self.base_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method=method,
        )

        # A timeout is mandatory: this module promises graceful degradation, and a
        # hung socket behind that promise is worse than a visible error.
        #
        # Bounded retry on transient statuses. Without it a 429 from the rerank
        # endpoint made the semantic arm degrade to keyword for that query, which
        # is indistinguishable from "the semantic layer found nothing" -- both a
        # robustness bug and a measurement-integrity bug.
        attempt = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                transient = exc.code == 429 or 500 <= exc.code < 600
                if not transient or attempt >= self.max_retries:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    delay = float(retry_after) if retry_after else 2.0 ** attempt
                except (TypeError, ValueError):
                    delay = 2.0 ** attempt
                time.sleep(min(delay, self.max_retry_wait))
                attempt += 1

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        # API accepts arrays, but we chunk to be safe if needed (though 32K input is large)
        # For simplicity in this module, we assume texts fit or we chunk if we were more robust.
        # Let's implement simple chunking for the embeddings call.
        all_embeddings = []
        for i in range(0, len(texts), 100):
            chunk = texts[i : i + 100]
            body = {"model": self.embed_model, "input": chunk}
            resp = self._request("POST", "/embeddings", body)
            
            # OpenAI-compatible response: {"data":[{"index":0,"embedding":[...]}]}
            # Order by `index` inside each chunk: if the service ever returns the
            # items out of order, positionally appending would silently pair every
            # document with the wrong vector and corrupt the ranking.
            data = resp.get("data", [])
            ordered = sorted(data, key=lambda item: item.get("index", 0))
            for item in ordered:
                all_embeddings.append(item.get("embedding", []))
        
        return all_embeddings

    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        if not docs:
            return []
        
        body = {
            "model": self.rerank_model,
            "query": query,
            "documents": docs,
        }
        resp = self._request("POST", "/rerank", body)

        # Parsing tolerance: accept 'results' or 'data', each item with 'index'/'document_index' 
        # and a score under 'relevance_score'/'score'.
        results_raw = resp.get("results") or resp.get("data")
        if not results_raw:
            return []

        parsed_results = []
        if isinstance(results_raw, list):
            for item in results_raw:
                # Extract index and score
                idx = item.get("index") if item.get("index") is not None else item.get("document_index")
                score = item.get("relevance_score") if item.get("relevance_score") is not None else item.get("score")
                
                if idx is not None and score is not None:
                    parsed_results.append({"index": int(idx), "score": float(score)})
        
        return parsed_results

    def is_available(self) -> bool:
        """Whether this provider can be used.

        Deliberately cheap and offline: it must not perform a network probe,
        because it runs on every ``SmartRetrieval()`` auto-selection. A wrong
        key, a dead endpoint or a rate limit surfaces on the first real call and
        degrades there -- which is where the fallback belongs.
        """
        return bool(self.api_key)

    def name(self) -> str:
        return "nan"

    def fingerprint(self) -> str:
        """Model id and endpoint, because both change the vector space."""
        return f"{self.name()}:{self.embed_model}:{self.base_url}"


class KeywordProvider(Provider):
    """
    Fallback: keyword-based similarity (pure Python, no deps).
    Uses weighted word overlap for similarity scoring.
    """

    def _tokenize(self, text: str) -> set[str]:
        # Simple tokenizer: lowercase, alphanumeric only
        import re
        return set(re.findall(r"\w+", text.lower()))

    def embed(self, texts: List[str]) -> List[List[float]]:
        # KeywordProvider doesn't return dense vectors. 
        # Returning sparse-like representation or empty is tricky for cosine sim.
        # However, the SmartRetrieval class will handle the logic.
        # For consistency with the interface, we might return a dummy/constant vector 
        # but semantic search will be bypassed if this provider is used.
        # Instead, we'll use this as a "null" embedding provider.
        return [[0.0] * 4096 for _ in texts]

    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        """Always returns empty for KeywordProvider as SmartRetrieval bypasses it."""
        return []

    def is_available(self) -> bool:
        return True

    def name(self) -> str:
        return "keyword"


class OpenAIProvider(Provider):
    """
    Generic: any OpenAI-compatible API.
    Requires 'openai' package to be installed, imported lazily.
    """

    def __init__(self, api_key: Optional[str] = None, base_url: Optional[str] = None, 
                 embed_model: str = "text-embedding-3-small", rerank_model: str = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.embed_model = embed_model
        self.rerank_model = rerank_model
        self.timeout = float(os.environ.get("OPENAI_TIMEOUT", "30"))

    def embed(self, texts: List[str]) -> List[List[float]]:
        import openai
        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=self.timeout)
        resp = client.embeddings.create(input=texts, model=self.embed_model)
        return [data.embedding for data in resp.data]

    def rerank(self, query: str, docs: List[str]) -> List[Dict[str, Any]]:
        # OpenAI doesn't have a native rerank endpoint in the standard SDK common usage, 
        # but many providers do. We'll implement if rerank_model is set via generic POST.
        if not self.rerank_model:
            return []
        
        # Note: This is a fallback implementation for OpenAI-compatible rerankers
        import urllib.request
        import json
        url = f"{self.base_url}/rerank"
        req = urllib.request.Request(
            url,
            data=json.dumps({"query": query, "documents": docs, "model": self.rerank_model}).encode("utf-8"),
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        # Mandatory timeout: this provider backs the same graceful-degradation
        # guarantee as NaNProvider, so a silent hang is not acceptable here either.
        with urllib.request.urlopen(req, timeout=self.timeout) as response:
            resp = json.loads(response.read().decode("utf-8"))
            # Same parsing logic as NaNProvider for compatibility
            results_raw = resp.get("results") or resp.get("data")
            parsed = []
            for item in results_raw:
                idx = item.get("index") if item.get("index") is not None else item.get("document_index")
                score = item.get("relevance_score") if item.get("relevance_score") is not None else item.get("score")
                if idx is not None and score is not None:
                    parsed.append({"index": int(idx), "score": float(score)})
            return parsed

    def is_available(self) -> bool:
        return self.api_key is not None

    def name(self) -> str:
        return "openai"

    def fingerprint(self) -> str:
        """Same generic client, env-configurable model and base URL."""
        return f"{self.name()}:{self.embed_model}:{self.base_url}"

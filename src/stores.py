import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

class EmbeddingStore:
    """
    Caches embeddings using content hashes to avoid redundant API calls.
    """

    def __init__(self, cache_path: Optional[str] = None):
        """
        Args:
            cache_path: Optional path to a JSON cache file for persistence across
                processes. When omitted the cache is in-memory only: a library must
                not drop a surprise file in whatever directory the caller happens to
                run from. In-memory still gives the win that matters -- the corpus is
                embedded once and reused for every query in the process.
        """
        self.cache_path = Path(cache_path) if cache_path else None

        self.hits = 0
        self.misses = 0
        self._cache: Dict[str, List[float]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        """Load the cache, or start empty when it cannot be read.

        The cache is a pure optimisation: an unreadable, corrupt, or wrongly
        shaped file is an empty cache, never an error in the retrieval path,
        and never a message on stdout (which carries the MCP protocol).
        """
        if not self.cache_path:
            return
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
        except (OSError, ValueError):
            # OSError covers missing file, permission denied, a directory in the
            # way; ValueError covers JSONDecodeError and undecodable bytes.
            self._cache = {}
            return
        if isinstance(loaded, dict):
            self._cache = loaded
        else:
            self._cache = {}

    def _save_cache(self) -> None:
        """Persist the cache, tolerating any write failure.

        Keys stay content-addressed -- sha256(f"{model}:{text}") -- so an entry
        can never go stale for the same text and model and no TTL or size cap
        is needed. A failed write costs only a future re-embed, and by contract
        it must not raise into the retrieval path.
        """
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_path, "w", encoding="utf-8") as f:
                json.dump(self._cache, f, indent=2)
        except OSError:
            # Read-only volume, path blocked by a file, disk full: keep serving
            # from memory instead of failing the search.
            pass

    def _compute_hash(self, model: str, text: str) -> str:
        return hashlib.sha256(f"{model}:{text}".encode("utf-8")).hexdigest()

    def vectors(self, provider: Any, texts: List[str]) -> List[List[float]]:
        """
        Returns vectors for given texts, using cache if available.
        """
        model_name = provider.name() # or model if provider allows
        # The spec says sha256(model + text). 
        # We use provider.name() as the model identifier for the hash.
        # In NaNProvider, we might want to be more specific if we knew the model.
        # But for the hash, provider.name() is a good enough proxy for the 'model' part.

        results: List[List[float]] = []
        missing_indices: List[int] = []
        missing_texts: List[str] = []

        for i, text in enumerate(texts):
            h = self._compute_hash(model_name, text)
            if h in self._cache:
                results.append(self._cache[h])
                self.hits += 1
            else:
                results.append([]) # Placeholder
                missing_indices.append(i)
                missing_texts.append(text)
                self.misses += 1

        if missing_indices:
            # Call provider for missing ones
            # Note: provider.embed(missing_texts)
            new_vectors = provider.embed(missing_texts)
            
            for idx, vec in zip(missing_indices, new_vectors):
                # We need to know which hash this was to store it
                # Let's recompute or store it.
                # Since we are in a loop, it's easier to just recompute.
                h_miss = self._compute_hash(model_name, texts[idx])
                self._cache[h_miss] = vec
                results[idx] = vec

            self._save_cache()

        return results

    def stats(self) -> Dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "size": len(self._cache)
        }

import sys
import json
import os
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

# Make src/ importable from this module regardless of the caller's cwd.
_SRC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import telemetry

def log_error(msg: str):
    sys.stderr.write(f"ERROR: {msg}\n")
    sys.stderr.flush()

def get_smart_retrieval():
    # Add src to path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    import smart_retrieval
    from providers import NaNProvider, KeywordProvider, OpenAIProvider
    from fusion import RRFFusion, WeightedFusion
    from stores import EmbeddingStore
    from memory import MemoryFactors

    # Load configuration from environment variables
    provider_name = os.environ.get("NAN_PROVIDER", "auto")
    fusion_name = os.environ.get("NAN_FUSION", "weighted")
    rerank_depth = int(os.environ.get("NAN_RERANK_DEPTH", "20"))
    top_k = int(os.environ.get("NAN_TOP_K", "10"))
    cache_path = os.environ.get("NAN_CACHE_PATH")
    engram_db = os.environ.get("NAN_ENGRAM_DB")
    
    # Determine Provider
    provider = None
    if provider_name == "nan":
        provider = NaNProvider()
    elif provider_name == "keyword":
        provider = KeywordProvider()
    elif provider_name == "openai":
        provider = OpenAIProvider()
    # "auto" is handled by SmartRetrieval's __init__ if provider is None

    # Determine Fusion
    # An unknown fusion name must fail loudly: silently falling back to the
    # default would make the setting a lie and the run unreproducible.
    fusion = None
    if fusion_name == "rrf":
        fusion = RRFFusion()
    elif fusion_name == "weighted":
        fusion = WeightedFusion()
    elif fusion_name == "gated":
        from fusion import GatedFusion
        fusion = GatedFusion(RRFFusion())
    else:
        raise ValueError(
            f"unknown NAN_FUSION={fusion_name!r}; expected weighted | rrf | gated"
        )

    # Determine Store
    store = EmbeddingStore(cache_path=cache_path)

    # Determine MemoryFactors
    memory_factors = MemoryFactors()

    return smart_retrieval.SmartRetrieval(
        provider=provider,
        fusion=fusion,
        store=store,
        rerank_depth=rerank_depth,
        top_k=top_k,
        memory_factors=memory_factors
    )

def get_engram_source():
    # Add src to path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    src_path = os.path.abspath(os.path.join(current_dir, '..', 'src'))
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    import sources
    return sources.EngramSource(db_path=os.environ.get("NAN_ENGRAM_DB") or None)

def get_telemetry() -> telemetry.NullTelemetry:
    """Telemetry is opt-in: only a NAN_TELEMETRY_PATH setting turns it on."""
    return telemetry.get_telemetry(os.environ.get("NAN_TELEMETRY_PATH"))


def _provider_name(retriever, results: List[Dict[str, Any]]) -> str:
    for r in results:
        name = r.get("provider")
        if isinstance(name, str) and name:
            return name
    try:
        return retriever.provider.name()
    except Exception:
        return ""


def run_smart_search(
    query: str,
    keyword_results: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 10,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """The single instrumented execution path for smart_search.

    Both transports (native bridge and MCP server) call this, so telemetry and
    the Engram-candidate fallback cannot drift between them.
    Returns (results, error); exactly one is None.
    """
    retriever = get_smart_retrieval()
    source = "candidates" if keyword_results is not None else None
    use_engram_candidates = os.environ.get("NAN_USE_ENGRAM_CANDIDATES", "true").lower() == "true"

    if keyword_results is None and use_engram_candidates:
        try:
            source_obj = get_engram_source()
            if not source_obj.is_available():
                return [], "Engram DB is unavailable. Please ensure Engram is running and ~/.engram/engram.db is accessible."
            keyword_results = source_obj.candidates(query, top_k=top_k)
            source = "engram_db"
        except ImportError:
            return [], "Keyword results were requested but EngramSource (src/sources.py) is missing. Please provide keyword_results or install the module."
        except Exception as e:
            return [], f"Error fetching candidates from Engram: {str(e)}"

    if keyword_results is None:
        keyword_results = []
        source = "none"

    started = time.monotonic()
    results = retriever.smart_search(query, keyword_results=keyword_results, top_k=top_k)
    latency_ms = (time.monotonic() - started) * 1000.0

    degraded_reason = next(
        (r["degraded_reason"] for r in results if r.get("degraded_reason")), None
    )
    get_telemetry().log_event(
        telemetry.event_fields(
            tool="smart_search",
            query=query,
            source=source,
            n_candidates=len(keyword_results),
            results=results,
            provider=_provider_name(retriever, results),
            degraded=degraded_reason is not None,
            degraded_reason=degraded_reason,
            latency_ms=latency_ms,
        )
    )
    return results, None


def run_find_related(
    obs_id: int,
    content: Optional[str] = None,
    corpus: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 5,
) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """The single instrumented execution path for find_related."""
    retriever = get_smart_retrieval()
    started = time.monotonic()
    results = retriever.find_related(obs_id, content=content, corpus=corpus, top_k=top_k)
    latency_ms = (time.monotonic() - started) * 1000.0
    get_telemetry().log_event(
        telemetry.event_fields(
            tool="find_related",
            obs_id=obs_id,
            n_corpus=len(corpus) if corpus else 0,
            results=results,
            provider=_provider_name(retriever, results),
            latency_ms=latency_ms,
        )
    )
    return results, None


def handle_call(name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
    if name == "smart_search":
        query = arguments.get("query")
        if not query:
            raise ValueError("Missing required parameter: query")

        results, error = run_smart_search(
            query,
            keyword_results=arguments.get("keyword_results"),
            top_k=arguments.get("top_k", 10),
        )
        if error is not None:
            return {"error": error}
        return {"content": [{"type": "text", "text": json.dumps(results)}]}

    elif name == "find_related":
        obs_id = arguments.get("obs_id")
        if obs_id is None:
            raise ValueError("Missing required parameter: obs_id")

        results, error = run_find_related(
            obs_id,
            content=arguments.get("content"),
            corpus=arguments.get("corpus"),
            top_k=arguments.get("top_k", 5),
        )
        if error is not None:
            return {"error": error}
        return {"content": [{"type": "text", "text": json.dumps(results)}]}

    else:
        raise ValueError(f"Tool '{name}' not found")

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params", {})

            if method == "initialize":
                # Echo the version the client asked for: we implement the common
                # initialize / tools.list / tools.call subset that every published
                # version shares. Pinning a stale constant made a current Pi
                # (which asks for >= 2025-06-18) negotiate down or reject us.
                negotiated = (params.get("protocolVersion") or "2025-06-18")
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "protocolVersion": negotiated,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "smart-retrieval-mcp", "version": "1.0.0"}
                    }
                }
            elif method == "tools/list":
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {
                        "tools": [
                            {
                                "name": "smart_search",
                                "description": "Perform smart search with semantic enhancement and reranking.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string"},
                                        "top_k": {"type": "integer", "default": 10},
                                        "keyword_results": {"type": "array", "items": {"type": "object"}}
                                    },
                                    "required": ["query"]
                                }
                            },
                            {
                                "name": "find_related",
                                "description": "Find semantically related observations.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "obs_id": {"type": "integer"},
                                        "content": {"type": "string"},
                                        "corpus": {"type": "array", "items": {"type": "object"}},
                                        "top_k": {"type": "integer", "default": 5}
                                    },
                                    "required": ["obs_id"]
                                }
                            }
                        ]
                    }
                }
            elif method == "tools/call":
                tool_name = params.get("name")
                tool_args = params.get("arguments", {})
                try:
                    result_data = handle_call(tool_name, tool_args)
                    # If result_data is a dict with 'error', we return it inside the result field
                    # so it's a successful tool call that contains an error message.
                    if isinstance(result_data, dict) and "error" in result_data:
                         response = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": {"content": [{"type": "text", "text": json.dumps(result_data)}] }
                        }
                    else:
                        response = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": result_data
                        }
                except Exception as e:
                    response = {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32603, "message": str(e)}
                    }
            elif method == "notifications/initialized":
                continue # Notifications don't require a response
            else:
                if request_id is not None:
                    response = {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32601, "message": f"Method '{method}' not found"}
                    }
                else:
                    continue # Ignore unknown notification

            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

        except json.JSONDecodeError:
            if request_id is not None:
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32700, "message": "Parse error"}
                }
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()
            else:
                log_error("Malformed JSON request (no ID found)")
        except Exception:
            log_error(traceback.format_exc())
            if request_id is not None:
                response = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {"code": -32603, "message": "Internal error"}
                }
                sys.stdout.write(json.dumps(response) + "\n")
                sys.stdout.flush()

if __name__ == "__main__":
    main()

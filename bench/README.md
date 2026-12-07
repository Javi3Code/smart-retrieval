# Benchmark Results

This directory contains the benchmarking suite for the `smart-retrieval` module and the LEGO composition.

## Arms

- `keyword`: Pure keyword search using `SmartRetrieval` with `KeywordProvider`. This is the fallback behavior.
- `semantic`: The current default semantic arm using `SmartRetrieval` with `NaNProvider` and `WeightedFusion`.
- `semantic-b`: The same arm against a second embeddings endpoint. Present only when one is declared (see
  [Two embedding endpoints in one run](#two-embedding-endpoints-in-one-run)).
- `engram`: A replica of Engram's first-stage retrieval using SQLite FTS5 (trigram).
- `engram+vectors`: The LEGO composition where Engram (first stage) provides candidates, which are then re-ranked using cosine similarity (semantic only).
- `engram+pipeline`: The full LEGO composition where Engram (first stage) provides candidates, which are then processed by the full `SmartRetrieval` pipeline (semantic + rerank + fusion).

## Ablation Study & Acceptance Rule

The ablation measures whether the LEGO composition actually pays off. It is allowed to say no: an arm
that loses is published with its reason, never tuned until it wins.

**Acceptance Rule:**
`engram+pipeline` must beat BOTH `engram` and `keyword` overall, must not regress the lexical class, and should beat `ours` (the `semantic` arm) — or we must explain why it cannot.

### Key Finding: The Engram Stage Ceiling
The LEGO composition inherits the recall limitations of the first-stage retriever. If the Engram FTS5 `MATCH` does not return a relevant document in its initial candidate set, the subsequent semantic and reranking layers cannot recover it. This "ceiling" is reported as `recall@40` of the Engram stage.

## Usage

Run the benchmark:
```bash
python3 bench/run_benchmark.py
```

Run specific arms:
```bash
python3 bench/run_benchmark.py --arms engram,engram+vectors,engram+pipeline,semantic,keyword
```

Run offline (keyword only):
```bash
python3 bench/run_benchmark.py --offline
```

## Two embedding endpoints in one run

A local-versus-remote embeddings decision needs both arms over the **same queries, the same candidate
pool and the same session**; two separate runs diffed by hand cannot guarantee any of that. Declare a
second endpoint and the run builds `semantic-b` next to `semantic`:

```bash
export NAN_API_KEY="$(security find-generic-password -s NAN_KEY -w)"   # the reranker stays here
python3 bench/run_benchmark.py \
    --embed-base-url-b http://127.0.0.1:8000/v1 \
    --embed-model-b qwen3-embedding
```

Both arms embed against their own endpoint and **share the rerank endpoint**, so the embeddings are the
only variable. The flags fall back to the environment, which reuses the provider's own vocabulary with a
`_B` suffix:

| Flag | Variable | Meaning |
| :--- | :--- | :--- |
| `--embed-base-url-b` | `NAN_EMBED_BASE_URL_B` | second embeddings endpoint. Without it (flag or variable) no second arm is run and the benchmark behaves exactly as before |
| `--embed-model-b` | `NAN_EMBED_MODEL_B` | embeddings model for that endpoint |
| — | `NAN_EMBED_API_KEY_B` | credential for that endpoint; falls back to the embed key the first arm already resolved |

These variables are read by the benchmark only. The provider resolves `NAN_EMBED_BASE_URL` /
`NAN_EMBED_MODEL` and never looks at the `_B` ones, so an ordinary run is untouched.

The run gains an **Embedding endpoint A/B** table: the same quality metrics as the summary table, plus
mean/p50/p95 latency per arm and each arm's endpoint, model and cache identity. Rows are the harness's
own metric functions and the percentiles come from the same per-query records — the table adds the mean
latency, not a second measurement. The A/B run writes `results/ab.md`, `results/ab-summary.json` and
`results/ab.json`, and leaves the committed `latest.*` evidence alone.

The embedding cache keys on the endpoint that produces the vectors, so one arm can never answer with the
other's embeddings. `--fusion keyword` replaces both providers with the keyword one, leaving nothing to
compare, and the run says so rather than printing an empty table.

## Structure

- `run_benchmark.py`: The main benchmark runner.
- `engram_engine.py`: A standalone SQLite FTS5 replica of Engram's engine.
- `corpus.jsonl`: The benchmark corpus.
- `queries.jsonl`: The benchmark queries with ground truth.
- `results/`: Directory containing the latest benchmark reports in JSON and Markdown.
  An A/B run writes `ab.md`, `ab-summary.json` and the git-ignored `ab.json` instead of overwriting them.

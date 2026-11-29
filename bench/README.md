# Benchmark Results

This directory contains the benchmarking suite for the `smart-retrieval` module and the LEGO composition.

## Arms

- `keyword`: Pure keyword search using `SmartRetrieval` with `KeywordProvider`. This is the fallback behavior.
- `semantic`: The current default semantic arm using `SmartRetrieval` with `NaNProvider` and `WeightedFusion`.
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

## Structure

- `run_benchmark.py`: The main benchmark runner.
- `engram_engine.py`: A standalone SQLite FTS5 replica of Engram's engine.
- `corpus.jsonl`: The benchmark corpus.
- `queries.jsonl`: The benchmark queries with ground truth.
- `results/`: Directory containing the latest benchmark reports in JSON and Markdown.

# Benchmark results

Corpus **70** observations · queries **75** (lexical 25 / paraphrase 25 / conceptual 25) · top_k **10**

Both arms rank the **same candidate pool** with the same keyword scores; only the ranking differs.

## Embedding endpoint A/B

Same queries, same candidate pool, same reranker, same session; only the embeddings endpoint differs. Quality and percentiles are the ones computed above — this table adds the mean latency, not a second measurement.

| | `semantic` | `semantic-b` |
| :--- | ---: | ---: |
| embed endpoint | http://127.0.0.1:8100/v1 | https://api.nan.builders/v1 |
| embed model | Qwen3-Embedding-8B-4bit-DWQ | qwen3-embedding |
| cache identity | nan:Qwen3-Embedding-8B-4bit-DWQ:http://127.0.0.1:8100/v1 | nan:qwen3-embedding:https://api.nan.builders/v1 |
| queries | 75 | 75 |
| recall@1 | 0.640 | 0.613 |
| recall@5 | 0.787 | 0.820 |
| recall@10 | 0.867 | 0.887 |
| mrr@10 | 0.831 | 0.817 |
| ndcg@5 | 0.766 | 0.766 |
| ndcg@10 | 0.798 | 0.792 |
| latency mean | 906.6 ms | 2290.1 ms |
| latency p50 | 468.7 ms | 918.9 ms |
| latency p95 | 4172.9 ms | 11067.2 ms |

**Engram first stage:** reachability@40 0.720 (share of queries with at least one target in its top 40) · recall@40 0.667 (mean share of targets covered). A reranker cannot beat reachability.

## Summary Metrics

| Metric | semantic | semantic-b |
| :--- | ---: | ---: |
| recall@1 | 0.640 | 0.613 |
| recall@5 | 0.787 | 0.820 |
| recall@10 | 0.867 | 0.887 |
| mrr@10 | 0.831 | 0.817 |
| ndcg@5 | 0.766 | 0.766 |
| ndcg@10 | 0.798 | 0.792 |
| p50/p95 latency | 468.7 ms / 4172.9 ms | 918.9 ms / 11067.2 ms |

## By Query Class

| Class | Arm | recall@1 | recall@5 | mrr@10 | ndcg@5 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| lexical | semantic | 0.900 | 0.920 | 0.920 | 0.915 |
| lexical | semantic-b | 0.860 | 0.880 | 0.880 | 0.875 |
| paraphrase | semantic | 0.620 | 0.760 | 0.700 | 0.706 |
| paraphrase | semantic-b | 0.620 | 0.920 | 0.755 | 0.787 |
| conceptual | semantic | 0.400 | 0.680 | 0.873 | 0.679 |
| conceptual | semantic-b | 0.360 | 0.660 | 0.817 | 0.637 |

## Pooling Report

The following IDs were retrieved by at least one arm but were not in the ground truth for their query:

**Total unjudged IDs: 1198**

| Query | Unjudged IDs |
| :--- | :--- |
| How to configure the NAN_API_KEY? | 32, 2, 34, 5, 6, 9, 10, 61, 31 |
| Integración de Engram con Pi | 2, 5, 7, 8, 9, 10, 55, 56, 57, 61 |
| using pyproject.toml for packaging | 32, 66, 9, 51, 19, 57, 27, 28, 29, 30 |
| git worktree management | 34, 70, 9, 16, 19, 23, 24, 25, 27, 29 |
| threshold de reranking | 2, 4, 5, 38, 36, 40, 9, 39, 37, 56 |
| subagent delegation protocol | 65, 2, 6, 9, 10, 12, 17, 18, 20, 61 |
| security of API tokens | 65, 1, 34, 35, 33, 6, 9, 10, 61 |
| receta de carbonara auténtica | 2, 5, 6, 37, 40, 10, 9, 45, 47, 55, 56 |
| Procedures for setting up the smart service's access info? | 32, 65, 2, 34, 6, 9, 10, 61, 31 |
| Cómo conectar la memoria con la interfaz de usuario | 2, 37, 7, 8, 9, 10, 5, 55, 56, 57 |
| managing requirements in recent scripting languages | 66, 58, 69, 6, 9, 10, 11, 15, 16, 19, 56 |
| methods for protecting secret access keys | 32, 33, 34, 35, 1, 6, 9, 10, 15, 57, 61 |
| instrucciones para cocinar pasta italiana clásica | 2, 5, 6, 40, 9, 10, 45, 47, 19, 55, 56 |
| metodología de desarrollo basada en tareas limitadas | 36, 9, 10, 15, 16, 19, 23, 55, 56, 57, 61 |
| maintaining several active states of work in parallel | 6, 9, 10, 16, 17, 19, 20, 55, 57, 58 |
| permanencia de datos entre ejecuciones | 33, 2, 35, 9, 10, 20, 55, 56, 57 |
| relation between reranking scores and semantic search quality | 2, 4, 36, 38, 5, 40, 39, 56 |
| cómo influye el proveedor de embeddings en la interfaz de Pi | 1, 36, 5, 6, 9, 10, 56, 61 |
| securing agent communications in the ODD framework | 33, 6, 9, 10, 11, 13, 16, 17, 18, 20, 31 |
| Python project structure for memory modules | 6, 7, 9, 10, 55, 57, 27, 28, 30 |
| managing code changes during bounded tasks | 70, 9, 14, 15, 19, 52, 22, 23 |
| comparación entre el fallback de palabras clave y el rerank semántico | 2, 3, 4, 5, 37, 39, 40, 9, 56 |
| how to protect long-term memory observations | 33, 6, 7, 9, 10, 20, 55, 56, 57 |
| delegación de tareas y gestión de credenciales | 32, 33, 34, 6, 9, 14, 17, 19, 61 |
| Docker containerization for consistency | 64, 32, 68, 6, 9, 10, 20, 52, 27, 63 |
| Unit testing best practices | 32, 66, 70, 9, 11, 19, 52, 23, 27, 61 |
| CI/CD pipelines delivery | 32, 65, 68, 6, 9, 10, 11, 51, 19, 61, 63 |
| asyncio and concurrency | 65, 2, 26, 6, 9, 10, 16, 19, 54, 27, 28, 61 |
| Kubernetes orchestration | 32, 65, 6, 9, 10, 51, 52, 61, 63 |
| TypeScript for web apps | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 68, 69, 70 |
| SQL vs NoSQL comparison | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 68, 69, 70 |
| Microservices architecture | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 64, 65, 66, 67, 68, 69, 70 |
| API rate limiting | 32, 1, 34, 65, 2, 33, 9, 10, 55, 31 |
| Cache invalidation strategies | 34, 6, 8, 9, 10, 55, 56, 57, 61 |
| JSONL format usage | 2, 5, 6, 8, 9, 10, 19, 56, 61, 31 |
| Linux command line | 32, 2, 68, 36, 6, 7, 9, 10, 19, 56, 59, 31 |
| Machine learning models | 2, 6, 5, 8, 9, 10, 37, 55, 56 |
| Webhooks integration | 2, 34, 6, 8, 9, 10, 12, 19, 61 |
| Data normalization | 33, 2, 67, 35, 5, 38, 9, 55, 56, 57 |
| Memory compaction | 6, 7, 8, 9, 10, 20, 56, 57, 62 |
| Environment variable secrets | 1, 34, 33, 6, 9, 10, 51, 27, 61, 31 |
| How to avoid direct entry of private info in software? | 33, 34, 35, 9, 10, 15, 27, 61, 31 |
| Utilizing separate software bundles for reliable application runs | 68, 6, 8, 9, 10, 11, 52, 21, 55, 27 |
| Implementing tiny checks to confirm programmatic logic | 32, 9, 10, 14, 15, 19, 52, 54, 25, 61 |
| Streamlining deployment through repetitive release processes | 68, 9, 10, 11, 51, 19, 55, 57, 29, 63 |
| Executing many operations simultaneously without pausing | 56, 6, 8, 9, 10, 14, 19, 54, 55, 22, 61 |
| Controlling large groups of isolated software packages | 66, 6, 9, 10, 16, 51, 52, 55, 27, 63 |
| Providing structural assurance for browser-based coding | 2, 36, 6, 9, 10, 11, 15, 51, 52, 19, 61 |
| Deciding on database varieties for information persistence | 2, 37, 6, 69, 8, 9, 10, 40, 55, 56, 57 |
| Constructing networks composed of numerous tiny units | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 64, 65, 66, 67, 68, 69, 70 |
| Regulating how often remote requests arrive | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70 |
| Refreshing or purging old entries in a short-term repository | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 63, 64, 65, 66, 67, 68, 69, 70 |
| One way to organize records as sequential lines | 64, 2, 8, 9, 10, 13, 19, 55, 56, 57 |
| Operating via terminal-based input sequences | 65, 2, 36, 6, 7, 8, 9, 10, 12, 56, 61 |
| Picking math-based logic for automated thinking | 2, 36, 5, 6, 9, 10, 16, 52, 55, 56 |
| Instantaneous alerts sent through web protocols | 34, 2, 66, 6, 8, 9, 10, 12, 55, 61 |
| Structuring details to minimize duplicate entries | 33, 34, 8, 9, 10, 19, 55, 56, 57, 61 |
| Reducing volume of kept records for efficiency | 64, 33, 6, 39, 8, 9, 10, 40, 56, 57, 61 |
| Relationship between reranking calibration and retrieval quality | 2, 4, 5, 37, 39, 40, 55, 56 |
| How embeddings impact the user interface | 33, 4, 5, 37, 6, 36, 9, 10, 56 |
| Securing communication in the ODD framework | 33, 2, 5, 6, 9, 10, 11, 13, 16, 56, 61 |
| Python module structure for memory management | 6, 7, 9, 10, 55, 57, 28, 30 |
| Managing code changes during bounded tasks | 70, 9, 14, 15, 19, 52, 22, 23 |
| Comparison of keyword fallback and semantic reranking | 2, 3, 4, 37, 5, 39, 40, 56 |
| How to protect long-term memory observations | 33, 6, 7, 9, 10, 20, 55, 56, 57 |
| Task delegation and credential management | 32, 33, 34, 69, 6, 9, 11, 17, 19 |
| Impact of semantic search on discovery vs keyword search | 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70 |
| Managing dependencies in large Python projects | 66, 68, 27, 9, 21, 58, 59, 28, 30 |
| Security of agent-to-parent interaction | 33, 35, 6, 9, 16, 18, 20, 31 |
| The role of reranking in precision and recall | 2, 4, 5, 37, 38, 36, 39, 56 |
| Benefits of using topic keys for organization | 66, 4, 36, 37, 39, 9, 10, 55, 56, 31 |
| Handling concurrency in Python with asyncio | 65, 26, 35, 6, 9, 19, 54, 27, 28, 61 |
| Impact of environment variables on API security | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70 |
| How semantic similarity improves discovery | 2, 3, 4, 5, 36, 38, 39, 40 |
| Relationship between data normalization and consistency | 33, 67, 35, 5, 38, 20, 55, 56, 57 |

_2026-12-07T13:43:27+0100 · `run_benchmark.py --arms semantic,semantic-b`_

import contextlib
import os
import sys
import math

# Add current directory to sys.path to allow importing from bench.run_benchmark
sys.path.append('bench')
try:
    from run_benchmark import recall_at_k, mrr_at_k, ndcg_at_k
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)


# Every endpoint knob the providers or the bench read. A leftover variable from
# the caller's shell would silently decide which arms a test builds.
_ENDPOINT_ENV_VARS = (
    "NAN_API_KEY",
    "NAN_BASE_URL",
    "NAN_TIMEOUT",
    "NAN_MAX_RETRIES",
    "NAN_MAX_RETRY_WAIT",
    "NAN_EMBED_BASE_URL",
    "NAN_EMBED_API_KEY",
    "NAN_EMBED_MODEL",
    "NAN_RERANK_BASE_URL",
    "NAN_RERANK_API_KEY",
    "NAN_RERANK_MODEL",
    "NAN_EMBED_BASE_URL_B",
    "NAN_EMBED_API_KEY_B",
    "NAN_EMBED_MODEL_B",
)


@contextlib.contextmanager
def scoped_env(**values):
    """A clean endpoint environment for one test, restored on the way out."""
    saved = dict(os.environ)
    try:
        for name in _ENDPOINT_ENV_VARS:
            os.environ.pop(name, None)
        for name, value in values.items():
            if value is not None:
                os.environ[name] = value
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _engine():
    """The real corpus, because the arm set depends on it being loadable."""
    from engram_engine import EngramEngine
    from run_benchmark import BENCH_DIR

    return EngramEngine(BENCH_DIR / "corpus.jsonl")


def _offline(provider, marker):
    """A provider with its two network calls replaced by markers.

    The cache-identity test measures vector identity, so the transport is
    irrelevant and must never reach a live endpoint.
    """
    provider.embed = lambda texts: [[float(marker), 0.0] for _ in texts]
    provider.rerank = lambda query, docs: []
    return provider

def test_metrics():
    # Test Data
    rel = [1, 3, 5]
    ret_perfect = [1, 3, 5, 2, 4]
    ret_reversed = [4, 2, 5, 3, 1]
    ret_empty = []
    ret_partial = [1, 2, 4]
    
    print("Running metric tests...")

    # --- Recall@K ---
    print("Testing recall_at_k...")
    assert recall_at_k(rel, ret_perfect, 3) == 1.0
    assert recall_at_k(rel, ret_perfect, 5) == 1.0
    assert recall_at_k(rel, ret_partial, 3) == 1/3
    assert recall_at_k(rel, ret_partial, 5) == 1/3
    assert recall_at_k(rel, ret_empty, 5) == 0.0
    assert recall_at_k(rel, [10, 11, 12], 3) == 0.0
    print("  [PASS] recall_at_k")

    # --- MRR@K ---
    print("Testing mrr_at_k...")
    assert mrr_at_k(rel, ret_perfect, 5) == 1.0
    assert mrr_at_k(rel, [2, 1, 4], 3) == 0.5
    assert mrr_at_k(rel, [2, 4, 3], 3) == 1/3
    assert mrr_at_k(rel, [10, 11, 12], 3) == 0.0
    assert mrr_at_k(rel, [2, 4, 1], 2) == 0.0
    print("  [PASS] mrr_at_k")

    # --- nDCG@K ---
    print("Testing ndcg_at_k...")
    # Perfect
    res = ndcg_at_k(rel, ret_perfect, 3)
    print(f"nDCG Perfect: {res}")
    assert math.isclose(res, 1.0)
    
    # Partial
    res = ndcg_at_k(rel, ret_partial, 3)
    print(f"nDCG Partial: {res}")
    expected = 1.0 / (1.0/math.log2(2) + 1.0/math.log2(3) + 1.0/math.log2(4))
    assert math.isclose(res, expected)
    
    # Reversed
    res = ndcg_at_k(rel, ret_reversed, 5)
    print(f"nDCG Reversed: {res}")
    # hits at i=2, 3, 4 -> log2(4), log2(5), log2(6)
    expected = (1.0/math.log2(4) + 1.0/math.log2(5) + 1.0/math.log2(6)) / (1.0/math.log2(2) + 1.0/math.log2(3) + 1.0/math.log2(4))
    print(f"nDCG Expected Reversed: {expected}")
    assert math.isclose(res, expected)
    
    # Empty
    assert ndcg_at_k(rel, ret_empty, 5) == 0.0
    
    # Single relevant item
    rel_single = [1]
    res = ndcg_at_k(rel_single, [1, 2, 3], 3)
    print(f"nDCG Single Perfect: {res}")
    assert math.isclose(res, 1.0)
    res = ndcg_at_k(rel_single, [2, 1, 3], 3)
    print(f"nDCG Single Non-Perfect: {res}")
    assert math.isclose(res, 1.0 / math.log2(3))
    print("  [PASS] ndcg_at_k")

    print("All metric tests passed!")

def test_wiring():
    """Verifies the expected call order (relevant, retrieved)."""
    print("Testing wiring (call order)...")
    rel = [1, 2, 3]
    ret = [4, 5, 1]
    
    # The call in run_benchmark is fn(relevant_ids, retrieved_ids)
    # If the order is correct:
    mrr_correct = mrr_at_k(rel, ret, 10) # 1/3
    # If swapped:
    mrr_swapped = mrr_at_k(ret, rel, 10) # 1/1 = 1.0
    
    assert math.isclose(mrr_correct, 1/3)
    assert not math.isclose(mrr_swapped, 1/3)
    print("  [PASS] wiring (call order)")



def test_engram_engine_scores_are_positive_and_normalised():
    """Engram's bm25 is negative-is-better; the replica must flip and normalise it.

    Regression guard for a real bug: emitting SQLite's raw bm25 made the fusion
    treat Engram's BEST hit as its worst (0.2 * -11.09 dominated every other
    term), which silently inverted every Engram arm in the ablation.
    """
    import json
    import tempfile
    from pathlib import Path
    from engram_engine import EngramEngine

    corpus = [
        {"id": 1, "title": "Git worktree management", "content": "git worktree manages branches without switching context"},
        {"id": 2, "title": "Carbonara recipe", "content": "guanciale and pecorino, never cream"},
        {"id": 3, "title": "Engram memory store", "content": "observations indexed for retrieval"},
    ]
    tmp = Path(tempfile.mkdtemp()) / "corpus.jsonl"
    tmp.write_text("\n".join(json.dumps(c) for c in corpus), encoding="utf-8")

    engine = EngramEngine(tmp)
    results = engine.search("git worktree", k=3)

    assert results, "expected at least one hit"
    scores = [r["keyword_score"] for r in results]
    assert all(s >= 0 for s in scores), f"scores must be positive, got {scores}"
    assert max(scores) == 1.0, f"best hit must normalise to 1.0, got {max(scores)}"
    assert results[0]["id"] == 1, "best hit must rank first, not last"
    assert scores == sorted(scores, reverse=True), "results must be ordered high-to-low"
    assert all("bm25_raw" in r for r in results), "raw bm25 should stay available for debugging"


def test_second_embed_endpoint_flag_reaches_the_arm():
    """--embed-base-url-b must build a second semantic arm on that endpoint."""
    from run_benchmark import build_arm_configs, build_parser

    with scoped_env(NAN_API_KEY="sk-test", NAN_BASE_URL="https://embed-a.invalid/v1"):
        args = build_parser().parse_args(
            [
                "--embed-base-url-b",
                "http://127.0.0.1:9999/v1",
                "--embed-model-b",
                "model-b",
            ]
        )
        arms, provider_a = build_arm_configs(args, _engine())

    assert list(arms) == [
        "keyword",
        "semantic",
        "semantic-b",
        "engram",
        "engram+vectors",
        "engram+pipeline",
    ], f"unexpected arm set: {list(arms)}"

    arm_a = arms["semantic"]["retriever"]
    arm_b = arms["semantic-b"]["retriever"]
    assert arm_b.provider.embed_base_url == "http://127.0.0.1:9999/v1"
    assert arm_b.provider.embed_model == "model-b"
    # Only embeddings move: the rerank half stays where the environment put it,
    # otherwise the A/B would measure two changes at once.
    assert arm_b.provider.rerank_base_url == provider_a.rerank_base_url
    assert arm_b.provider.rerank_model == provider_a.rerank_model
    # Same ranking recipe on both sides, so the endpoint is the only difference.
    assert type(arm_b.fusion) is type(arm_a.fusion)
    print("  [PASS] second embed endpoint reaches the arm")


def test_second_embed_endpoint_falls_back_to_the_environment():
    """Flags first, then the NAN_EMBED_*_B variables; nothing declared, no arm."""
    from run_benchmark import build_parser, second_embed_endpoint

    with scoped_env(
        NAN_EMBED_BASE_URL_B="http://127.0.0.1:9998/v1",
        NAN_EMBED_MODEL_B="env-model",
    ):
        spec = second_embed_endpoint(build_parser().parse_args([]))
    assert spec == {
        "base_url": "http://127.0.0.1:9998/v1",
        "model": "env-model",
        "api_key": None,
    }, f"environment fallback lost: {spec}"

    with scoped_env(
        NAN_EMBED_BASE_URL_B="http://127.0.0.1:9998/v1",
        NAN_EMBED_MODEL_B="env-model",
        NAN_EMBED_API_KEY_B="local-key",
    ):
        spec = second_embed_endpoint(
            build_parser().parse_args(
                [
                    "--embed-base-url-b",
                    "http://127.0.0.1:9997/v1",
                    "--embed-model-b",
                    "flag-model",
                ]
            )
        )
    assert spec == {
        "base_url": "http://127.0.0.1:9997/v1",
        "model": "flag-model",
        "api_key": "local-key",
    }, f"flags must win over the environment: {spec}"

    # Nothing declared anywhere -> the run is the run we had before.
    with scoped_env(NAN_API_KEY="sk-test", NAN_EMBED_API_KEY_B="local-key"):
        assert second_embed_endpoint(build_parser().parse_args([])) is None
    print("  [PASS] second embed endpoint environment fallback")


def test_second_embed_model_without_base_url_is_refused():
    """A model alone names no endpoint, so the run must stop instead of guessing."""
    from run_benchmark import build_parser, second_embed_endpoint

    with scoped_env():
        try:
            second_embed_endpoint(build_parser().parse_args(["--embed-model-b", "model-b"]))
        except SystemExit as exc:
            assert "embed-base-url-b" in str(exc), f"unhelpful message: {exc}"
        else:
            raise AssertionError("a model without an endpoint must not be accepted")
    print("  [PASS] second embed model without endpoint is refused")


def test_keyword_fusion_leaves_nothing_to_compare():
    """--fusion keyword makes both providers the keyword one, so no second arm."""
    from run_benchmark import build_arm_configs, build_parser

    with scoped_env(NAN_API_KEY="sk-test"):
        args = build_parser().parse_args(
            ["--fusion", "keyword", "--embed-base-url-b", "http://127.0.0.1:9999/v1"]
        )
        arms, _ = build_arm_configs(args, _engine())

    assert "semantic" in arms
    assert "semantic-b" not in arms, (
        "two identical keyword columns must not be published as an A/B"
    )
    print("  [PASS] keyword fusion leaves nothing to compare")


def test_two_embed_endpoints_do_not_share_cached_vectors():
    """Two endpoints, two vector spaces: one cache must not answer for the other."""
    from providers import NaNProvider
    from run_benchmark import provider_with_embed_endpoint
    from stores import EmbeddingStore

    with scoped_env(NAN_API_KEY="sk-test", NAN_BASE_URL="https://embed-a.invalid/v1"):
        provider_a = _offline(NaNProvider(), marker=1.0)
        provider_b = _offline(
            provider_with_embed_endpoint("http://127.0.0.1:9999/v1", "model-b"), marker=2.0
        )

    assert provider_a.fingerprint() != provider_b.fingerprint(), (
        "the two arms must not share a vector-space identity: "
        f"{provider_a.fingerprint()} vs {provider_b.fingerprint()}"
    )

    # One store, the way a shared cache file would be shared in a real run.
    text = "same text, two embedding endpoints"
    store = EmbeddingStore()
    vec_a = store.vectors(provider_a, [text])
    vec_b = store.vectors(provider_b, [text])

    assert vec_a != vec_b, "the second endpoint silently reused the first endpoint's vectors"
    stats = store.stats()
    assert stats["misses"] == 2 and stats["hits"] == 0, f"expected two misses: {stats}"
    assert stats["size"] == 2, f"expected one entry per vector space: {stats}"
    print("  [PASS] two embed endpoints never share cached vectors")


def test_default_invocation_builds_the_same_arms_as_before():
    """With no second endpoint declared, the arm set and --arms/--offline are untouched."""
    from run_benchmark import build_arm_configs, build_parser, select_arms

    with scoped_env(NAN_API_KEY="sk-test"):
        arms, _ = build_arm_configs(build_parser().parse_args([]), _engine())
        assert list(arms) == [
            "keyword",
            "semantic",
            "engram",
            "engram+vectors",
            "engram+pipeline",
        ], f"the default arm set changed: {list(arms)}"

        offline, _ = build_arm_configs(build_parser().parse_args(["--offline"]), _engine())
        # `--offline` only removes the semantic arm; the LEGO arms are gated on the
        # key alone, so with a key set they still run. That is today's behaviour,
        # pinned here so splitting the arms could not quietly change it.
        assert list(offline) == [
            "keyword",
            "engram",
            "engram+vectors",
            "engram+pipeline",
        ], f"--offline changed: {list(offline)}"

        selected = select_arms(arms, build_parser().parse_args(["--arms", "semantic,keyword"]))
        assert list(selected) == ["keyword", "semantic"], f"--arms changed: {list(selected)}"

        # The fusion mapping moved into a helper; it must still be the historical
        # one, and the keyword recipe must still be a keyword provider.
        from fusion import GatedFusion, RRFFusion, WeightedFusion
        from providers import KeywordProvider

        for name, fusion_type in (
            ("weighted", WeightedFusion),
            ("rrf", RRFFusion),
            ("gated", GatedFusion),
        ):
            retriever = build_arm_configs(
                build_parser().parse_args(["--fusion", name]), _engine()
            )[0]["semantic"]["retriever"]
            assert type(retriever.fusion) is fusion_type, f"--fusion {name} changed"
        keyword_arm = build_arm_configs(
            build_parser().parse_args(["--fusion", "keyword"]), _engine()
        )[0]["semantic"]["retriever"]
        assert isinstance(keyword_arm.provider, KeywordProvider), "--fusion keyword changed"

    with scoped_env():
        offline_no_key, _ = build_arm_configs(
            build_parser().parse_args(["--offline"]), _engine()
        )
        assert list(offline_no_key) == ["keyword"], f"--offline without a key: {list(offline_no_key)}"
    print("  [PASS] default invocation builds the same arms")


def _ab_rows():
    """Two arms, three queries: the first arm ranks the target first, the second doesn't."""
    from run_benchmark import METRICS

    return [
        {
            "arm": arm,
            "query": query,
            "class": "lexical",
            "relevant": [1],
            "retrieved": retrieved,
            "latency_ms": latency,
            "error": None,
            **{name: fn([1], retrieved) for name, fn in METRICS.items()},
        }
        for arm, latency, retrieved in (
            ("semantic", 100.0, [1, 2]),
            ("semantic-b", 10.0, [2, 1]),
        )
        for query in ("q1", "q2", "q3")
    ]


def test_ab_comparison_reuses_the_harness_metrics_and_adds_latency():
    """The two-endpoint table must not be a second metric implementation."""
    from run_benchmark import METRICS, render_ab_comparison, summarize, summarize_ab

    arm_names = ["semantic", "semantic-b"]
    metric_names = list(METRICS)
    rows = _ab_rows()

    report = summarize(rows, arm_names, metric_names, ("lexical",))
    ab = summarize_ab(report, rows, arm_names, metric_names)

    for arm in arm_names:
        for name in metric_names:
            assert ab["arms"][arm][name] == report["arms"][arm][name], (
                f"{arm} {name} must come from summarize(), not be recomputed"
            )
        assert ab["arms"][arm]["latency_p50_ms"] == report["arms"][arm]["p50_latency_ms"]
        assert ab["arms"][arm]["latency_p95_ms"] == report["arms"][arm]["p95_latency_ms"]
    assert ab["arms"]["semantic"]["latency_mean_ms"] == 100.0
    assert ab["arms"]["semantic-b"]["latency_mean_ms"] == 10.0

    table = "\n".join(render_ab_comparison(ab))
    for expected in ("`semantic`", "`semantic-b`", "| recall@1 |", "latency mean", "latency p95"):
        assert expected in table, f"missing {expected!r} in:\n{table}"
    assert "100.0 ms" in table and "10.0 ms" in table, f"latency missing:\n{table}"
    print("  [PASS] A/B comparison reuses metrics and adds latency")


def test_ab_section_reaches_the_report_only_when_both_arms_ran():
    """One run, two embedding endpoints, both described from the providers that ran."""
    from run_benchmark import (
        METRICS,
        attach_ab_comparison,
        build_arm_configs,
        build_parser,
        select_arms,
        summarize,
    )

    metric_names = list(METRICS)
    rows = _ab_rows()
    arm_names = ["semantic", "semantic-b"]

    with scoped_env(NAN_API_KEY="sk-test", NAN_BASE_URL="https://embed-a.invalid/v1"):
        args = build_parser().parse_args(
            ["--embed-base-url-b", "http://127.0.0.1:9999/v1", "--embed-model-b", "model-b"]
        )
        arms, _ = build_arm_configs(args, _engine())
        report = summarize(rows, arm_names, metric_names, ("lexical",))
        assert attach_ab_comparison(report, rows, arms, metric_names) is True

    ab = report["ab_comparison"]["arms"]
    assert ab["semantic"]["embed_base_url"] == "https://embed-a.invalid/v1"
    assert ab["semantic-b"]["embed_base_url"] == "http://127.0.0.1:9999/v1"
    assert ab["semantic-b"]["embed_model"] == "model-b"
    assert ab["semantic"]["cache_identity"] != ab["semantic-b"]["cache_identity"], (
        "two endpoints must be reported under two cache identities"
    )
    assert "ab_comparison" in report and report["ab_comparison"]["arms"]["semantic"]["recall@1"] == 1.0

    # A filtered run that never built the second arm gets no A/B section.
    filtered = select_arms(arms, build_parser().parse_args(["--arms", "semantic"]))
    single = summarize(rows, ["semantic"], metric_names, ("lexical",))
    assert attach_ab_comparison(single, rows, filtered, metric_names) is False
    assert "ab_comparison" not in single
    print("  [PASS] A/B section reaches the report only with both arms")


def test_rerank_depth_flag_reaches_both_semantic_arms():
    """A depth experiment must be one run with one depth, not two edits apart.

    The default is the module's documented 20, so an unflagged run is the run we
    already publish; a flag has to move both embedding arms together, or the A/B
    would compare two pipelines instead of two endpoints.
    """
    from run_benchmark import build_arm_configs, build_parser

    with scoped_env(NAN_API_KEY="sk-test", NAN_BASE_URL="https://embed-a.invalid/v1"):
        default_args = build_parser().parse_args(
            ["--embed-base-url-b", "http://127.0.0.1:9999/v1", "--embed-model-b", "model-b"]
        )
        default_arms, _ = build_arm_configs(default_args, _engine())
        assert default_arms["semantic"]["retriever"].rerank_depth == 20
        assert default_arms["semantic-b"]["retriever"].rerank_depth == 20

        args = build_parser().parse_args(
            [
                "--rerank-depth",
                "7",
                "--embed-base-url-b",
                "http://127.0.0.1:9999/v1",
                "--embed-model-b",
                "model-b",
            ]
        )
        arms, _ = build_arm_configs(args, _engine())

    assert arms["semantic"]["retriever"].rerank_depth == 7
    assert arms["semantic-b"]["retriever"].rerank_depth == 7
    # The LEGO arms reuse the same pipeline; leaving them at the default would
    # make one run report two depths under one flag.
    assert arms["engram+pipeline"]["retriever"].smart_retrieval.rerank_depth == 7
    print("  [PASS] rerank depth reaches every semantic arm")


def test_rerank_depth_experiment_never_overwrites_published_evidence():
    """A non-default depth is an experiment, so it must not publish latest.*."""
    from run_benchmark import build_parser, is_publishing_run

    with scoped_env(NAN_API_KEY="sk-test"):
        full_run = build_parser().parse_args([])
        assert is_publishing_run(full_run, {"keyword", "semantic"}) is True

        depth_run = build_parser().parse_args(["--rerank-depth", "10"])
        assert is_publishing_run(depth_run, {"keyword", "semantic"}) is False, (
            "a depth experiment overwrote the committed ablation"
        )

        subset_run = build_parser().parse_args(["--arms", "semantic"])
        assert is_publishing_run(subset_run, {"keyword", "semantic"}) is False

        ab_run = build_parser().parse_args(["--embed-base-url-b", "http://127.0.0.1:9999/v1"])
        assert is_publishing_run(ab_run, {"keyword", "semantic", "semantic-b"}) is False

        offline_run = build_parser().parse_args(["--offline"])
        assert is_publishing_run(offline_run, {"keyword"}) is False
    print("  [PASS] depth experiments do not publish committed evidence")


def test_aggregate_reports_median_and_spread_across_runs():
    """Three runs are a distribution, not three point estimates to pick from."""
    from aggregate_runs import aggregate, render_markdown

    def report(recall1, p50, arm="semantic"):
        return {
            "ab_comparison": {
                "arms": {
                    arm: {
                        "queries": 75,
                        "recall@1": recall1,
                        "latency_p50_ms": p50,
                    }
                }
            }
        }

    runs = [report(0.60, 400.0), report(0.70, 500.0), report(0.80, 600.0)]
    agg = aggregate(runs)

    assert agg["runs"] == 3
    recall = agg["arms"]["semantic"]["recall@1"]
    assert recall["values"] == [0.60, 0.70, 0.80], recall
    assert recall["median"] == 0.70, recall
    assert recall["min"] == 0.60 and recall["max"] == 0.80, recall
    lat = agg["arms"]["semantic"]["latency_p50_ms"]
    assert (lat["median"], lat["min"], lat["max"]) == (500.0, 400.0, 600.0), lat

    table = "\n".join(render_markdown(agg))
    assert "0.700" in table, table
    assert "0.600" in table and "0.800" in table, table
    assert "3 runs" in table or "Runs: 3" in table, table
    print("  [PASS] repeated runs aggregate to median and min-max spread")


def test_aggregate_drops_an_arm_or_metric_missing_from_a_run():
    """A distribution over different things is not a distribution."""
    from aggregate_runs import aggregate

    runs = [
        {"arms": {"semantic": {"recall@1": 0.6, "mrr@10": 0.7}}},
        {"arms": {"semantic": {"recall@1": 0.7}}},
        {"arms": {"semantic": {"recall@1": 0.8}, "semantic-b": {"recall@1": 0.5}}},
    ]
    agg = aggregate(runs)

    assert agg["runs"] == 3
    assert agg["arms"]["semantic"]["recall@1"]["values"] == [0.6, 0.7, 0.8]
    assert "mrr@10" not in agg["arms"]["semantic"], (
        "a metric missing from a run is not a spread"
    )
    assert "semantic-b" not in agg["arms"], (
        "an arm missing from runs must not be presented"
    )
    print("  [PASS] incomplete arms and metrics are dropped, not averaged")


if __name__ == "__main__":
    # Runner last, so every test above is defined before it is called.
    try:
        test_metrics()
        test_wiring()
        test_engram_engine_scores_are_positive_and_normalised()
        test_second_embed_endpoint_flag_reaches_the_arm()
        test_second_embed_endpoint_falls_back_to_the_environment()
        test_second_embed_model_without_base_url_is_refused()
        test_keyword_fusion_leaves_nothing_to_compare()
        test_two_embed_endpoints_do_not_share_cached_vectors()
        test_default_invocation_builds_the_same_arms_as_before()
        test_ab_comparison_reuses_the_harness_metrics_and_adds_latency()
        test_ab_section_reaches_the_report_only_when_both_arms_ran()
        print("All bench tests passed.")
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)

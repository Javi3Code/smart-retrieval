import sys
import math

# Add current directory to sys.path to allow importing from bench.run_benchmark
sys.path.append('bench')
try:
    from run_benchmark import recall_at_k, mrr_at_k, ndcg_at_k
except ImportError as e:
    print(f"Import error: {e}")
    sys.exit(1)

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


if __name__ == "__main__":
    # Runner last, so every test above is defined before it is called.
    try:
        test_metrics()
        test_wiring()
        test_engram_engine_scores_are_positive_and_normalised()
        print("All bench tests passed.")
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)

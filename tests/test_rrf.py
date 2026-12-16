from app.retriever import _rrf_fusion


def test_chunk_ranked_first_in_both_lists_has_higher_rrf_score():
    fused = _rrf_fusion(
        vector_indices=[0, 1],
        bm25_indices=[0, 2],
    )
    scores = dict(fused)

    assert scores[0] == 2 / 61
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
    assert fused[0][0] == 0


def test_rrf_ties_preserve_candidate_rank_order_stably():
    vector_indices = [1, 0]
    bm25_indices = [2, 0]

    first = _rrf_fusion(vector_indices, bm25_indices)
    second = _rrf_fusion(vector_indices, bm25_indices)

    assert first == second
    assert [index for index, _ in first] == [0, 1, 2]
    assert first[1][1] == first[2][1]

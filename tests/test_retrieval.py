from services.retrieval import reciprocal_rank_fusion


def test_rrf_boosts_document_present_in_both_lists():
    vec_rows = [
        {"id": 1, "error_code": "A", "incident_description": "d1", "resolution": "r1"},
        {"id": 2, "error_code": "B", "incident_description": "d2", "resolution": "r2"},
    ]
    lex_rows = [
        {"id": 3, "error_code": "C", "incident_description": "d3", "resolution": "r3"},
        {"id": 2, "error_code": "B", "incident_description": "d2", "resolution": "r2"},
    ]
    fused = reciprocal_rank_fusion(vec_rows, lex_rows, k=60, top_n=5)
    # Doc 2 appears at rank 2 in both lists -> highest combined RRF score
    assert fused[0].id == 2
    assert fused[0].rrf_score > fused[1].rrf_score


def test_rrf_handles_empty_lexical_list():
    vec_rows = [
        {"id": 10, "error_code": "X", "incident_description": "dx", "resolution": "rx"},
    ]
    fused = reciprocal_rank_fusion(vec_rows, [], k=60, top_n=5)
    assert len(fused) == 1
    assert fused[0].id == 10
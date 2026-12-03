from unittest.mock import MagicMock
from services.observability import ObservabilityTracker


def test_observability_noops_cleanly_without_client():
    tracker = ObservabilityTracker(client=None)
    tracker._initialized = True
    # Should not raise any exception
    tracker.log_rag_trace("query", 0, [], {"category": "Database"}, True, 120.5)


def test_observability_logs_trace_and_score_when_enabled():
    mock_langfuse = MagicMock()
    tracker = ObservabilityTracker(client=mock_langfuse)
    tracker.log_rag_trace("query", 2, [{"ticket_id": 2}], {"category": "Database"}, True, 250.0)

    mock_langfuse.trace.assert_called_once()
    mock_langfuse.flush.assert_called_once()
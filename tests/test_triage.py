"""Tests for ticket triage: classifier, agent, anomaly detector, Kafka producer."""
import pytest
import json
from unittest.mock import patch, MagicMock

from app.classifier import TicketClassifier, CATEGORIES
from app.anomaly import TicketAnomalyDetector
from app.agent import TriageAgent, search_faq


@pytest.fixture
def classifier():
    return TicketClassifier._keyword_fallback()


@pytest.fixture
def detector():
    return TicketAnomalyDetector()


# ── Classifier ─────────────────────────────────────────────────────────────

def test_classifier_returns_valid_fields(classifier):
    cat, pri, conf = classifier.predict("I was charged twice this month")
    assert cat in CATEGORIES
    assert pri in ("P1", "P2", "P3")
    assert 0.0 <= conf <= 1.0

def test_billing_classified(classifier):
    cat, _, _ = classifier.predict("invoice shows wrong charges, need refund")
    assert cat == "billing"

def test_technical_classified(classifier):
    cat, _, _ = classifier.predict("app crashes with 500 error on export")
    assert cat == "technical"

def test_urgent_is_p1(classifier):
    _, pri, _ = classifier.predict("URGENT: production down, outage right now")
    assert pri == "P1"

def test_abuse_is_p1(classifier):
    _, pri, _ = classifier.predict("phishing email fraud unauthorized access")
    assert pri == "P1"

def test_feature_request_is_p3(classifier):
    _, pri, _ = classifier.predict("it would be nice to add dark mode support")
    assert pri == "P3"


# ── FAQ search ─────────────────────────────────────────────────────────────

def test_faq_returns_string_for_known_query():
    result = search_faq("how do I reset my password")
    assert result is not None
    assert isinstance(result, str)
    assert len(result) > 10

def test_faq_returns_none_for_unknown():
    result = search_faq("xkcd jabberwocky nonsense query")
    assert result is None


# ── Agent template fallback ────────────────────────────────────────────────

def test_agent_template_reply_no_faq():
    agent = TriageAgent()
    agent._chain = None  # force template fallback
    result = agent.generate_reply("Crash", "App broken", "technical", "P2", None)
    assert "auto_reply" in result
    assert "summary" in result
    assert "suggested_action" in result
    assert isinstance(result["auto_reply"], str)
    assert len(result["auto_reply"]) > 10

def test_agent_with_faq_includes_answer():
    agent = TriageAgent()
    agent._chain = None
    faq = "To reset your password go to Settings → Security."
    result = agent.generate_reply("Password", "Can't login", "general", "P3", faq)
    assert faq in result["auto_reply"]


# ── Anomaly detector ───────────────────────────────────────────────────────

def test_detector_ingests_without_error(detector):
    for _ in range(10):
        detector.ingest("login broken", "technical")

def test_detector_returns_list(detector):
    assert isinstance(detector.get_recent_spikes(), list)

def test_detector_spike_fires_on_high_volume():
    """Populate history then send a burst — z-score should trigger."""
    import statistics
    det = TicketAnomalyDetector()
    cat = "technical"
    bucket = det._bucket_key()
    # Seed history with low counts
    from datetime import datetime, timedelta
    for i in range(10):
        fake_ts = datetime.utcnow() - timedelta(minutes=5 * (10 - i))
        det._counts[cat].append((fake_ts, 2))
    # Now simulate a spike
    det._current[f"{cat}:{bucket}"] = 50
    det._check_spike(cat, bucket)
    spikes = det.get_recent_spikes()
    assert len(spikes) >= 1
    assert spikes[0]["category"] == cat


# ── Kafka producer ─────────────────────────────────────────────────────────

def test_ticket_producer_payload():
    from app.kafka_producer import TicketProducer
    with patch("app.kafka_producer.Producer") as MockProducer:
        mock_inst = MagicMock()
        MockProducer.return_value = mock_inst

        producer = TicketProducer()
        tid = producer.send("App crash", "Getting 500 on export", "user_42")

        assert mock_inst.produce.called
        call_kwargs = mock_inst.produce.call_args
        value = json.loads(call_kwargs.kwargs["value"].decode())
        assert value["subject"] == "App crash"
        assert value["body"] == "Getting 500 on export"
        assert value["user_id"] == "user_42"
        assert value["ticket_id"].startswith("TKT-")

def test_ticket_producer_returns_ticket_id():
    from app.kafka_producer import TicketProducer
    with patch("app.kafka_producer.Producer"):
        producer = TicketProducer()
        tid = producer.send("Subject", "Body")
        assert tid.startswith("TKT-")

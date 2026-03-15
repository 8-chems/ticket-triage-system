"""FastAPI service — HTTP interface on top of the triage pipeline."""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn, logging, uuid
from datetime import datetime
from collections import deque

from app.incremental_classifier import IncrementalClassifier
from app.agent import TriageAgent
from app.kafka_producer import TicketProducer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Ticket Triage API", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

classifier: Optional[IncrementalClassifier] = None
agent: Optional[TriageAgent] = None
kafka_producer: Optional[TicketProducer] = None
_store: deque = deque(maxlen=1000)
_stats = {"total": 0, "escalated": 0, "auto_replied": 0,
          "by_category": {}, "by_priority": {}, "by_sentiment": {}}


@app.on_event("startup")
async def startup():
    global classifier, agent, kafka_producer
    classifier = IncrementalClassifier.load()
    agent = TriageAgent()
    try:
        kafka_producer = TicketProducer()
    except Exception as e:
        logger.warning(f"Kafka producer unavailable: {e}")


class TicketRequest(BaseModel):
    subject: str
    body: str
    user_id: Optional[str] = None
    send_to_kafka: bool = True
    # Optional: provide ground truth label to trigger partial_fit
    true_category: Optional[str] = None


@app.post("/tickets")
def submit_ticket(req: TicketRequest):
    if not classifier:
        raise HTTPException(503, "Not ready")

    text = f"{req.subject}\n\n{req.body}"
    category, priority, confidence = classifier.predict(text)

    # If ground truth provided, update the model immediately
    if req.true_category:
        classifier.partial_fit(text, req.true_category)
        category = req.true_category

    escalated = priority == "P1" or confidence < 0.45
    agent_result = agent.process(req.subject, req.body, category, priority)

    final_category = agent_result.get("category", category)
    final_priority = agent_result.get("priority", priority)

    # Online learning on high-confidence predictions
    if confidence >= 0.75 and not escalated and not req.true_category:
        classifier.partial_fit(text, final_category)

    ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
    record = {
        "ticket_id": ticket_id,
        "subject": req.subject,
        "body": req.body[:300],
        "user_id": req.user_id,
        "category": final_category,
        "priority": final_priority,
        "confidence": confidence,
        "confidence_label": agent_result.get("confidence_label", "medium"),
        "reasoning": agent_result.get("reasoning", ""),
        "escalated": escalated,
        "escalation_reason": (
            f"P1 {final_category}." if final_priority == "P1"
            else f"Low confidence ({confidence:.2f})." if confidence < 0.45
            else None
        ),
        "auto_reply": agent_result.get("auto_reply"),
        "reply_tone": agent_result.get("reply_tone", "informative"),
        "summary": agent_result.get("summary", ""),
        "suggested_action": agent_result.get("suggested_action", ""),
        "escalation_note": agent_result.get("escalation_note", "none"),
        "estimated_resolution_time": agent_result.get("estimated_resolution_time", ""),
        "sentiment": agent_result.get("sentiment", "neutral"),
        "frustration_score": agent_result.get("frustration_score", 0),
        "urgency_signals": agent_result.get("urgency_signals", []),
        "churn_risk": agent_result.get("churn_risk", "low"),
        "faq_match": agent_result.get("faq_match", False),
        "model_samples": classifier._trained_samples,
        "timestamp": datetime.utcnow().isoformat(),
    }

    _store.appendleft(record)
    _stats["total"] += 1
    if escalated: _stats["escalated"] += 1
    if record["auto_reply"]: _stats["auto_replied"] += 1
    _stats["by_category"][final_category] = _stats["by_category"].get(final_category, 0) + 1
    _stats["by_priority"][final_priority] = _stats["by_priority"].get(final_priority, 0) + 1
    sent = agent_result.get("sentiment", "neutral")
    _stats["by_sentiment"][sent] = _stats["by_sentiment"].get(sent, 0) + 1

    if req.send_to_kafka and kafka_producer:
        try:
            kafka_producer.send(req.subject, req.body, req.user_id or "api")
            kafka_producer.flush(timeout=2.0)
        except Exception as e:
            logger.warning(f"Kafka send failed: {e}")

    return record


@app.get("/tickets")
def list_tickets(limit: int = 50, category: Optional[str] = None):
    items = list(_store)[:limit]
    if category:
        items = [t for t in items if t["category"] == category]
    return items


@app.get("/metrics")
def metrics():
    total = _stats["total"]
    model_stats = classifier.get_stats() if classifier else {}
    return {
        **_stats,
        "auto_reply_rate_pct": round(_stats["auto_replied"] / max(total, 1) * 100, 1),
        "escalation_rate_pct": round(_stats["escalated"] / max(total, 1) * 100, 1),
        "model": model_stats,
    }


@app.post("/feedback")
def feedback(ticket_id: str, true_category: str):
    """Endpoint for human agents to provide ground truth — triggers partial_fit."""
    if not classifier:
        raise HTTPException(503, "Not ready")
    ticket = next((t for t in _store if t["ticket_id"] == ticket_id), None)
    if not ticket:
        raise HTTPException(404, "Ticket not found")
    text = f"{ticket['subject']}\n\n{ticket['body']}"
    classifier.partial_fit(text, true_category)
    return {"message": f"Model updated with label '{true_category}' for {ticket_id}",
            "total_samples": classifier._trained_samples}


@app.get("/model/stats")
def model_stats():
    if not classifier:
        raise HTTPException(503, "Not ready")
    return classifier.get_stats()


@app.get("/health")
def health():
    return {"status": "ok", "kafka": kafka_producer is not None,
            "classifier": classifier is not None,
            "agent": agent is not None,
            "model_samples": classifier._trained_samples if classifier else 0}


if __name__ == "__main__":
    from app.config import get_settings
    s = get_settings()
    uvicorn.run("app.main:app", host=s.api_host, port=s.api_port, reload=True)

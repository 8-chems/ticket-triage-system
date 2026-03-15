"""
Kafka Consumer — reads raw tickets, runs full triage pipeline, publishes results.
Calls partial_fit() on every high-confidence ticket to keep the model learning.
"""
from __future__ import annotations

import json
import logging
import signal
import time

from confluent_kafka import Consumer, Producer, KafkaError
from app.config import get_settings
from app.incremental_classifier import IncrementalClassifier
from app.agent import TriageAgent

logger = logging.getLogger(__name__)
_running = True


def _signal_handler(sig, frame):
    global _running
    logger.info("Shutting down consumer...")
    _running = False


signal.signal(signal.SIGTERM, _signal_handler)
signal.signal(signal.SIGINT, _signal_handler)


def _kafka_config(is_consumer: bool) -> dict:
    s = get_settings()
    base = {"bootstrap.servers": s.kafka_bootstrap_servers}
    if s.kafka_sasl_username and s.kafka_sasl_password:
        base.update({
            "security.protocol": "SASL_SSL",
            "sasl.mechanism": "PLAIN",
            "sasl.username": s.kafka_sasl_username,
            "sasl.password": s.kafka_sasl_password,
        })
    if is_consumer:
        base.update({
            "group.id": s.kafka_group_id,
            "auto.offset.reset": "latest",
            "enable.auto.commit": False,
        })
    else:
        base.update({"client.id": "ticket-triage-producer", "acks": "all"})
    return base


def run_consumer():
    settings = get_settings()
    classifier = IncrementalClassifier.load()
    agent = TriageAgent()

    consumer = Consumer(_kafka_config(is_consumer=True))
    producer = Producer(_kafka_config(is_consumer=False))
    consumer.subscribe([settings.kafka_input_topic])

    logger.info(f"Consumer ready — {settings.kafka_input_topic} → {settings.kafka_output_topic}")

    processed = errors = 0
    last_save = time.time()

    while _running:
        msg = consumer.poll(timeout=1.0)
        if msg is None:
            continue
        if msg.error():
            if msg.error().code() != KafkaError._PARTITION_EOF:
                logger.error(f"Consumer error: {msg.error()}")
                errors += 1
            continue

        try:
            raw = json.loads(msg.value().decode("utf-8"))
            ticket_id = raw.get("ticket_id", "unknown")
            subject = raw.get("subject", "")
            body = raw.get("body", "")
            user_id = raw.get("user_id", "anonymous")
            text = f"{subject}\n\n{body}".strip()

            # 1. Incremental classifier
            category, priority, confidence = classifier.predict(text)

            # 2. Escalation
            escalated = priority == "P1" or confidence < 0.45
            escalation_reason = (
                f"P1 {category} — immediate attention required." if priority == "P1"
                else f"Low confidence ({confidence:.2f}) — needs human review."
                if confidence < 0.45 else None
            )

            # 3. LangChain multi-chain agent
            agent_result = agent.process(subject, body, category, priority)
            final_category = agent_result.get("category", category)
            final_priority = agent_result.get("priority", priority)

            # 4. Online learning — update model on high-confidence predictions
            if confidence >= 0.75 and not escalated:
                classifier.partial_fit(text, final_category)

            # 5. Save model every 5 minutes
            if time.time() - last_save > 300:
                classifier.save()
                last_save = time.time()

            # 6. Publish result
            result = {
                "ticket_id": ticket_id,
                "subject": subject,
                "body": body[:200],
                "user_id": user_id,
                "category": final_category,
                "priority": final_priority,
                "confidence": confidence,
                "confidence_label": agent_result.get("confidence_label", "medium"),
                "reasoning": agent_result.get("reasoning", ""),
                "escalated": escalated,
                "escalation_reason": escalation_reason,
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
                "timestamp": raw.get("timestamp"),
            }

            producer.produce(
                topic=settings.kafka_output_topic,
                key=ticket_id.encode(),
                value=json.dumps(result).encode(),
            )
            producer.poll(0)
            consumer.commit(message=msg)

            processed += 1
            logger.info(
                f"[{ticket_id}] {final_category}/{final_priority} "
                f"conf={confidence:.2f} sentiment={result['sentiment']} "
                f"churn={result['churn_risk']}"
            )

            if processed % 50 == 0:
                stats = classifier.get_stats()
                logger.info(f"Model: {stats['trained_samples']} samples, "
                            f"accuracy={stats['rolling_accuracy_pct']}%")

        except json.JSONDecodeError as e:
            logger.error(f"Bad JSON: {e}")
            consumer.commit(message=msg)
        except Exception as e:
            logger.exception(f"Processing error: {e}")
            errors += 1

    classifier.save()
    producer.flush(10)
    consumer.close()
    logger.info(f"Shutdown. processed={processed} errors={errors}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    run_consumer()

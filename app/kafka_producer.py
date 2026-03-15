"""
Kafka Producer — sends raw support tickets to the input topic.

Usage:
    python -m app.kafka_producer --subject "App crash" --body "Getting 500 on /api/export"
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime

from confluent_kafka import Producer, KafkaException
from app.config import get_settings

logger = logging.getLogger(__name__)


def _producer_config() -> dict:
    s = get_settings()
    cfg = {
        "bootstrap.servers": s.kafka_bootstrap_servers,
        "client.id": "ticket-producer",
        "acks": "all",
        "retries": 3,
    }
    if s.kafka_sasl_username and s.kafka_sasl_password:
        cfg.update({
            "security.protocol": "SASL_SSL",
            "sasl.mechanism": "PLAIN",
            "sasl.username": s.kafka_sasl_username,
            "sasl.password": s.kafka_sasl_password,
        })
    return cfg


class TicketProducer:
    """
    Publishes raw ticket events to Kafka.
    Message schema:
        { ticket_id, subject, body, user_id, timestamp }
    """

    def __init__(self):
        self._producer = Producer(_producer_config())
        self.topic = get_settings().kafka_input_topic
        logger.info(f"TicketProducer → {self.topic}")

    def send(self, subject: str, body: str, user_id: str = "anonymous") -> str:
        ticket_id = f"TKT-{uuid.uuid4().hex[:8].upper()}"
        payload = {
            "ticket_id": ticket_id,
            "subject": subject,
            "body": body,
            "user_id": user_id,
            "timestamp": datetime.utcnow().isoformat(),
        }
        self._producer.produce(
            topic=self.topic,
            key=ticket_id.encode(),
            value=json.dumps(payload).encode(),
            on_delivery=self._cb,
        )
        self._producer.poll(0)
        return ticket_id

    def flush(self, timeout: float = 10.0):
        self._producer.flush(timeout)

    @staticmethod
    def _cb(err, msg):
        if err:
            logger.error(f"Delivery error: {err}")
        else:
            logger.debug(f"Sent to {msg.topic()}[{msg.partition()}]@{msg.offset()}")


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO)
    p = argparse.ArgumentParser()
    p.add_argument("--subject", required=True)
    p.add_argument("--body", required=True)
    p.add_argument("--user-id", default="cli-user")
    args = p.parse_args()

    producer = TicketProducer()
    tid = producer.send(args.subject, args.body, args.user_id)
    producer.flush()
    print(f"Sent ticket_id={tid}")

"""
Ticket classifier: DistilBERT fine-tuned → 6 categories.
Falls back to zero-shot then keyword if no model is found.
"""
from __future__ import annotations

import logging
import pickle
from pathlib import Path

logger = logging.getLogger(__name__)

CATEGORIES = ["billing", "technical", "feature_request", "abuse", "urgent", "general"]
PRIORITY_MAP = {
    "urgent": "P1", "abuse": "P1",
    "technical": "P2", "billing": "P2",
    "feature_request": "P3", "general": "P3",
}
LOCAL_PATH = Path("models/classifier.pkl")


class TicketClassifier:
    def __init__(self, model, label2id: dict, id2label: dict):
        self.model = model
        self.label2id = label2id
        self.id2label = id2label

    def predict(self, text: str) -> tuple[str, str, float]:
        result = self.model(text[:512])
        top = max(result[0], key=lambda x: x["score"])
        category = self.id2label.get(top["label"], top["label"])
        priority = PRIORITY_MAP.get(category, "P3")
        return category, priority, round(top["score"], 4)

    def save_local(self, path: Path = LOCAL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "label2id": self.label2id, "id2label": self.id2label}, f)

    @classmethod
    def load(cls, path: Path = LOCAL_PATH) -> "TicketClassifier":
        import os
        mlflow_uri = os.getenv("MLFLOW_CLASSIFIER_URI")
        if mlflow_uri:
            try:
                import mlflow.pyfunc
                w = mlflow.pyfunc.load_model(mlflow_uri)
                return w._model_impl.python_model.classifier
            except Exception as e:
                logger.warning(f"MLflow load failed: {e}")

        if path.exists():
            with open(path, "rb") as f:
                return cls(**pickle.load(f))

        logger.warning("No trained model — using keyword fallback.")
        return cls._keyword_fallback()

    @classmethod
    def _keyword_fallback(cls) -> "TicketClassifier":
        keywords = {
            "urgent":          ["urgent", "asap", "emergency", "critical", "down", "outage", "losing"],
            "billing":         ["invoice", "charge", "refund", "payment", "billing", "subscription", "billed"],
            "technical":       ["error", "bug", "crash", "broken", "500", "503", "failed", "exception"],
            "abuse":           ["spam", "abuse", "fraud", "hack", "unauthorized", "phishing", "illegal"],
            "feature_request": ["feature", "request", "suggestion", "add", "would be nice", "support for"],
        }
        label2id = {c: i for i, c in enumerate(CATEGORIES)}
        id2label = {i: c for i, c in enumerate(CATEGORIES)}

        class KwModel:
            def __call__(self, text):
                t = text.lower()
                scores = {c: sum(kw in t for kw in kws) for c, kws in keywords.items()}
                scores["general"] = 0
                best = max(scores, key=lambda k: scores[k]) if any(scores.values()) else "general"
                n = len(CATEGORIES)
                return [[
                    {"label": k, "score": 0.85 if k == best else 0.15 / (n - 1)}
                    for k in CATEGORIES
                ]]

        return cls(KwModel(), label2id, id2label)

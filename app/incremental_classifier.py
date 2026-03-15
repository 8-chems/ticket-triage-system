"""
Incremental classification model — learns continuously from new tickets.

Uses SGDClassifier with partial_fit() so the model updates with every
ticket that comes through Kafka, without retraining from scratch.

Pipeline:
  raw text
    → HashingVectorizer (stateless, no vocab needed)
    → TfidfTransformer (incremental via partial stats)
    → SGDClassifier.partial_fit()  ← online learning
"""
from __future__ import annotations

import logging
import pickle
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

CATEGORIES = ["billing", "technical", "feature_request", "abuse", "urgent", "general"]
LOCAL_PATH = Path("models/incremental_classifier.pkl")

# Seed training data — gives the model a starting point before live tickets arrive
SEED_DATA = [
    ("I was charged twice for my subscription this month please refund", "billing"),
    ("My invoice shows the wrong amount I need a refund immediately", "billing"),
    ("Payment failed but money was deducted from my account", "billing"),
    ("I want to cancel my subscription and get a refund", "billing"),
    ("The app crashes every time I open the settings screen error 500", "technical"),
    ("Getting a 500 internal server error on the export endpoint", "technical"),
    ("API returns 503 service unavailable since this morning", "technical"),
    ("Login page is broken nothing happens when I click submit", "technical"),
    ("It would be great if you could add dark mode to the dashboard", "feature_request"),
    ("Please add CSV export for the analytics reports", "feature_request"),
    ("Would love a mobile app for iOS", "feature_request"),
    ("Can you add keyboard shortcuts to the editor", "feature_request"),
    ("Someone is using my account without my permission this is fraud", "abuse"),
    ("I received a phishing email pretending to be from your company", "abuse"),
    ("This user is sending me harassment messages please ban them", "abuse"),
    ("Unauthorized charges on my account I think I was hacked", "abuse"),
    ("CRITICAL our entire production system is down we are losing money every minute", "urgent"),
    ("URGENT all API calls returning 503 for the last 30 minutes outage", "urgent"),
    ("Emergency our payment processing is completely broken ASAP", "urgent"),
    ("How do I change my email address on my account", "general"),
    ("What are your business hours for support", "general"),
    ("Where can I find the documentation for the API", "general"),
    ("How do I invite team members to my workspace", "general"),
] * 10  # repeat for better initial fit


class IncrementalClassifier:
    """
    Online learning classifier that improves with every new ticket.

    - HashingVectorizer: converts text to sparse feature vectors
      without needing a fixed vocabulary (perfect for streaming)
    - SGDClassifier: supports partial_fit() for incremental updates
    - Thread-safe: uses a lock so Kafka consumer can update the model
      concurrently while predictions are being served
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._vectorizer = HashingVectorizer(
            n_features=2**16,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
        )
        self._clf = SGDClassifier(
            loss="modified_huber",   # gives probability estimates
            max_iter=1,
            warm_start=True,
            random_state=42,
            n_jobs=-1,
        )
        self._label_encoder = LabelEncoder()
        self._label_encoder.fit(CATEGORIES)

        self._trained_samples = 0
        self._accuracy_history: deque = deque(maxlen=200)
        self._category_counts: dict[str, int] = {c: 0 for c in CATEGORIES}
        self._recent_updates: deque = deque(maxlen=100)

        # Seed with initial data
        self._seed()

    # ------------------------------------------------------------------ #
    # Public API                                                           #
    # ------------------------------------------------------------------ #

    def predict(self, text: str) -> tuple[str, str, float]:
        """Returns (category, priority, confidence)."""
        PRIORITY_MAP = {
            "urgent": "P1", "abuse": "P1",
            "technical": "P2", "billing": "P2",
            "feature_request": "P3", "general": "P3",
        }
        with self._lock:
            X = self._vectorizer.transform([self._preprocess(text)])
            label_idx = self._clf.predict(X)[0]
            proba = self._clf.predict_proba(X)[0]
            confidence = float(np.max(proba))
            category = self._label_encoder.inverse_transform([label_idx])[0]

        priority = PRIORITY_MAP.get(category, "P3")
        return category, priority, round(confidence, 4)

    def partial_fit(self, text: str, true_category: str):
        """
        Update the model with one new confirmed example.
        Called by the Kafka consumer after human review or
        high-confidence auto-classification.
        """
        if true_category not in CATEGORIES:
            logger.warning(f"Unknown category: {true_category}")
            return

        with self._lock:
            X = self._vectorizer.transform([self._preprocess(text)])
            y = self._label_encoder.transform([true_category])
            self._clf.partial_fit(X, y, classes=np.arange(len(CATEGORIES)))
            self._trained_samples += 1
            self._category_counts[true_category] = self._category_counts.get(true_category, 0) + 1
            self._recent_updates.appendleft({
                "text": text[:80],
                "category": true_category,
                "timestamp": datetime.utcnow().isoformat(),
                "total_samples": self._trained_samples,
            })

        logger.debug(f"Model updated with sample #{self._trained_samples}: {true_category}")

    def record_accuracy(self, predicted: str, actual: str):
        """Call after receiving ground truth to track rolling accuracy."""
        self._accuracy_history.append(1 if predicted == actual else 0)

    def get_stats(self) -> dict:
        acc = round(np.mean(list(self._accuracy_history)) * 100, 1) if self._accuracy_history else None
        return {
            "trained_samples": self._trained_samples,
            "rolling_accuracy_pct": acc,
            "category_distribution": dict(self._category_counts),
            "recent_updates": list(self._recent_updates)[:10],
        }

    # ------------------------------------------------------------------ #
    # Persistence                                                          #
    # ------------------------------------------------------------------ #

    def save(self, path: Path = LOCAL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "clf": self._clf,
                "trained_samples": self._trained_samples,
                "category_counts": self._category_counts,
            }, f)
        logger.info(f"Incremental classifier saved → {path} ({self._trained_samples} samples)")

    @classmethod
    def load(cls, path: Path = LOCAL_PATH) -> "IncrementalClassifier":
        instance = cls()  # seeds from SEED_DATA
        if path.exists():
            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)
                instance._clf = data["clf"]
                instance._trained_samples = data["trained_samples"]
                instance._category_counts = data["category_counts"]
                logger.info(f"Loaded classifier from {path} ({instance._trained_samples} samples)")
            except Exception as e:
                logger.warning(f"Could not load saved classifier: {e} — using seeded model")
        return instance

    # ------------------------------------------------------------------ #
    # Internal                                                             #
    # ------------------------------------------------------------------ #

    def _preprocess(self, text: str) -> str:
        return text.lower().strip()

    def _seed(self):
        """Fit on seed data so the model is usable from the first request."""
        texts = [self._preprocess(t) for t, _ in SEED_DATA]
        labels = [c for _, c in SEED_DATA]
        X = self._vectorizer.transform(texts)
        y = self._label_encoder.transform(labels)
        self._clf.partial_fit(X, y, classes=np.arange(len(CATEGORIES)))
        self._trained_samples = len(SEED_DATA)
        for _, cat in SEED_DATA:
            self._category_counts[cat] = self._category_counts.get(cat, 0) + 1
        logger.info(f"Incremental classifier seeded with {len(SEED_DATA)} examples.")

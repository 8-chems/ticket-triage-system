# 🎫 LLM-Powered Support Ticket Triage System

> Classifies, prioritises, and auto-replies to support tickets using a **multi-chain LangChain + Groq** architecture, an **incremental SGD classifier** that learns from every ticket, streamed via **real Kafka**, with a live **Streamlit** dashboard.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Kafka](https://img.shields.io/badge/Kafka-7.6-black)
![LangChain+Groq](https://img.shields.io/badge/LangChain+Groq-llama3--70b-orange)
![MLflow](https://img.shields.io/badge/MLflow-2.13-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)

---

## Architecture

```
  Ticket (subject + body)
         │
         ▼
  ┌──────────────────┐    confluent-kafka     ┌─────────────────────────────┐
  │  FastAPI /tickets │───────────────────────►│  Topic: tickets-raw         │
  └──────────────────┘                        └──────────────┬──────────────┘
                                                             │
                                                             ▼
                                              ┌─────────────────────────────┐
                                              │       Triage Consumer        │
                                              │  IncrementalClassifier       │
                                              │  (SGDClassifier.partial_fit) │
                                              │           │                  │
                                              │  LangChain Agent — 4 chains  │
                                              │  SentimentChain              │
                                              │  ClassificationChain         │
                                              │  ReplyChain                  │
                                              │  SummaryChain                │
                                              └──────────────┬──────────────┘
                                                             │
                                              ┌──────────────▼──────────────┐
                                              │  Topic: tickets-triaged      │
                                              └──────────────┬──────────────┘
                                                             │
                                           ┌─────────────────┴──────────────┐
                                           ▼                                 ▼
                                   Streamlit Dashboard              FastAPI /tickets
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Online Classification** | `SGDClassifier` with `partial_fit()` — learns from every new ticket |
| **LangChain** | 4-chain LCEL architecture on `llama3-70b-8192` via Groq |
| **Streaming** | Real `confluent-kafka` producer + consumer, 3 partitions |
| **Experiment Tracking** | MLflow — params, metrics, model registry |
| **CI/CD** | GitHub Actions — lint → train → quality gate → Docker → deploy |
| **UI** | Streamlit — live charts, sentiment heatmap, learning curve |

---

## LangChain — 4 LCEL Chains

Each chain has a single focused responsibility:

```python
# Chain 1 — SentimentChain
# Output: {sentiment, frustration_score, urgency_signals, churn_risk}
sentiment_chain = sentiment_prompt | ChatGroq(...) | JsonOutputParser()

# Chain 2 — ClassificationChain
# Output: {category, priority, confidence_label, reasoning}
classification_chain = classification_prompt | ChatGroq(...) | JsonOutputParser()

# Chain 3 — ReplyChain  (uses sentiment from chain 1 to adjust tone)
# Output: {auto_reply, tone}
reply_chain = reply_prompt | ChatGroq(temperature=0.4) | JsonOutputParser()

# Chain 4 — SummaryChain  (uses reasoning + churn_risk from earlier chains)
# Output: {summary, suggested_action, escalation_note, estimated_resolution_time}
summary_chain = summary_prompt | ChatGroq(...) | JsonOutputParser()
```

---

## Incremental Classification

`SGDClassifier.partial_fit()` updates the model with each new confirmed ticket — no full retraining:

```python
# Auto-update on high-confidence predictions (≥ 0.75)
classifier.partial_fit(text, confirmed_category)

# Human feedback via /feedback endpoint triggers immediate update
classifier.partial_fit(text, true_category)
```

The Streamlit dashboard shows a live **learning curve** as the model trains.

---

## Quick Start

```bash
git clone https://github.com/yourname/ticket-triage-system
cd ticket-triage-system
cp .env.example .env
# Add GROQ_API_KEY to .env — free at console.groq.com

docker compose up -d
```

| Service | URL |
|---|---|
| FastAPI | http://localhost:8001/docs |
| Streamlit | http://localhost:8502 |
| Kafka UI | http://localhost:8081 |
| MLflow | http://localhost:5001 |

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `POST /tickets` | POST | Submit ticket — classify + 4 chains + Kafka publish |
| `POST /feedback` | POST | Provide ground truth → triggers `partial_fit()` |
| `GET /tickets` | GET | List tickets (filter by category) |
| `GET /metrics` | GET | Throughput, rates, model stats |
| `GET /model/stats` | GET | Training samples, accuracy, distribution |
| `GET /health` | GET | Component status |

---

## Streamlit Visualizations

1. **KPI row** — total, auto-replied, escalated, churn risk, confidence, frustration
2. **Category bar chart** — volume by category
3. **Priority donut** — P1/P2/P3 split
4. **Sentiment bar chart** — positive/neutral/frustrated/angry distribution
5. **Incremental learning curve** — training samples over time via `partial_fit()`
6. **Frustration × Category heatmap** — where frustration concentrates by ticket type

---

## CI/CD

```
Push to main
  ├─ 1. Lint (ruff) + Tests (pytest with real Kafka service container)
  ├─ 2. Train + MLflow (quality gate: accuracy ≥ 0.75)
  ├─ 3. Docker build → GHCR
  └─ 4. SSH rolling deploy
```

**Required secrets** — `GROQ_API_KEY`, `MLFLOW_TRACKING_URI`, `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_KEY`

---

## Project Structure

```
ticket-triage-system/
├── app/
│   ├── main.py                   # FastAPI
│   ├── incremental_classifier.py # SGDClassifier with partial_fit()
│   ├── agent.py                  # 4-chain LangChain + Groq agent
│   ├── kafka_producer.py         # confluent-kafka producer
│   ├── kafka_consumer.py         # triage + online learning worker
│   └── config.py
├── models/
│   ├── train.py
│   └── quality_gate.py
├── tests/
│   └── test_triage.py
├── streamlit_app.py              # Live dashboard
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── .env.example
```

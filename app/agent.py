"""
LangChain + Groq triage agent — multi-chain architecture.

Four separate LCEL chains, each with a focused responsibility:
  1. SentimentChain       — tone, frustration score, churn risk
  2. ClassificationChain  — validates and refines classifier output
  3. ReplyChain           — generates customer-facing auto-reply
  4. SummaryChain         — ops team summary + action + ETA

All chains run on llama3-70b-8192 via Groq.
Falls back to rule-based templates if GROQ_API_KEY is not set.
"""
from __future__ import annotations

import logging
from typing import Optional

from app.config import get_settings

logger = logging.getLogger(__name__)

FAQ = {
    "password reset": "To reset your password go to Settings → Security → Reset Password. You'll receive an email within 2 minutes.",
    "cancel subscription": "To cancel visit Account → Billing → Cancel Plan. Cancellations take effect at end of billing period.",
    "refund": "We offer a 30-day money-back guarantee. Contact billing@company.com with your order ID.",
    "api rate limit": "Free: 100 req/min. Pro: 1,000 req/min. Rate limit headers are included in all responses.",
    "export data": "Export from Settings → Data → Export. CSV and JSON formats supported.",
    "two factor": "Enable 2FA in Settings → Security → Two-Factor Authentication.",
    "invoice": "Invoices are emailed on the 1st of each month. Find them at Account → Billing → Invoice History.",
    "integration": "We integrate with Slack, Jira, GitHub, Zapier and 200+ apps. See docs.company.com/integrations.",
    "dark mode": "Dark mode is available in Settings → Appearance → Theme.",
    "mobile app": "Our iOS and Android apps are available on the App Store and Google Play.",
    "sso": "SSO is available on Enterprise plans. Contact sales@company.com to set up SAML 2.0.",
    "data privacy": "We are GDPR and SOC 2 Type II compliant. See our privacy policy at company.com/privacy.",
}


def search_faq(text: str) -> Optional[str]:
    text_lower = text.lower()
    best, best_score = None, 0
    for key, answer in FAQ.items():
        score = sum(w in text_lower for w in key.split())
        if score > best_score:
            best_score = score
            best = answer
    return best if best_score >= 1 else None


# ──────────────────────────────────────────────────────────────────────────────
# Chain builders
# ──────────────────────────────────────────────────────────────────────────────

def _llm(settings, temperature: float = 0.2, max_tokens: int = 512):
    from langchain_groq import ChatGroq
    return ChatGroq(
        model="llama3-70b-8192",
        api_key=settings.groq_api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_sentiment_chain(settings):
    """
    Analyses customer tone and frustration level.
    Output: {sentiment, frustration_score, urgency_signals, churn_risk}
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a customer experience analyst. "
            "Analyse the emotional tone of the support message. "
            "Respond ONLY with JSON — no markdown, no preamble. "
            "Keys: "
            "sentiment (positive/neutral/frustrated/angry), "
            "frustration_score (integer 0-10), "
            "urgency_signals (list of up to 3 phrases signalling urgency, or []), "
            "churn_risk (low/medium/high).",
        ),
        (
            "human",
            "Subject: {subject}\nMessage: {body}\n\nReturn the JSON.",
        ),
    ])
    return prompt | _llm(settings, temperature=0.1, max_tokens=256) | JsonOutputParser()


def build_classification_chain(settings):
    """
    Validates and refines the ML classifier output.
    Output: {category, priority, confidence_label, reasoning}
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a support ticket routing expert. "
            "Validate or correct the predicted classification. "
            "Respond ONLY with JSON — no markdown, no preamble. "
            "Keys: "
            "category (billing/technical/feature_request/abuse/urgent/general), "
            "priority (P1/P2/P3), "
            "confidence_label (high/medium/low), "
            "reasoning (one sentence).",
        ),
        (
            "human",
            "Subject: {subject}\nMessage: {body}\n\n"
            "Predicted category: {predicted_category}\n"
            "Predicted priority: {predicted_priority}\n\n"
            "Validate this and return the JSON.",
        ),
    ])
    return prompt | _llm(settings, temperature=0.1) | JsonOutputParser()


def build_reply_chain(settings):
    """
    Generates a warm, personalised customer-facing auto-reply.
    Output: {auto_reply, tone}
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a friendly, professional customer support agent. "
            "Write a helpful, personalised reply. Adjust tone to match the customer's sentiment. "
            "Respond ONLY with JSON — no markdown, no preamble. "
            "Keys: "
            "auto_reply (2-4 sentences, warm and helpful), "
            "tone (empathetic/informative/apologetic/reassuring).",
        ),
        (
            "human",
            "Category: {category}\nPriority: {priority}\n"
            "Customer sentiment: {sentiment}\nFrustration score: {frustration_score}/10\n\n"
            "Subject: {subject}\nMessage: {body}\n\n"
            "FAQ context (use if relevant): {faq_answer}\n\n"
            "Write the reply JSON.",
        ),
    ])
    return prompt | _llm(settings, temperature=0.4) | JsonOutputParser()


def build_summary_chain(settings):
    """
    Produces an internal ops summary for the support team.
    Output: {summary, suggested_action, escalation_note, estimated_resolution_time}
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a support operations analyst. "
            "Produce a concise internal summary for the support team. "
            "Respond ONLY with JSON — no markdown, no preamble. "
            "Keys: "
            "summary (1 sentence), "
            "suggested_action (concrete next step), "
            "escalation_note (who to involve, or 'none'), "
            "estimated_resolution_time (e.g. '2 hours', '1 business day').",
        ),
        (
            "human",
            "Category: {category}\nPriority: {priority}\n"
            "Reasoning: {reasoning}\nChurn risk: {churn_risk}\n\n"
            "Subject: {subject}\nMessage: {body}\n\n"
            "Return the ops summary JSON.",
        ),
    ])
    return prompt | _llm(settings, temperature=0.2) | JsonOutputParser()


# ──────────────────────────────────────────────────────────────────────────────
# Main agent
# ──────────────────────────────────────────────────────────────────────────────

class TriageAgent:
    """
    Orchestrates four LangChain LCEL chains:

        Ticket input
             │
             ├──► SentimentChain       → tone, frustration_score, churn_risk
             │
             ├──► ClassificationChain  → validated category + reasoning
             │         (uses sentiment as context)
             │
             ├──► ReplyChain           → customer-facing auto-reply
             │         (uses sentiment + validated category)
             │
             └──► SummaryChain         → ops summary + action + ETA
                       (uses reasoning + churn_risk)
    """

    def __init__(self):
        settings = get_settings()
        self._ready = bool(settings.groq_api_key)

        if self._ready:
            try:
                self._sentiment_chain = build_sentiment_chain(settings)
                self._classification_chain = build_classification_chain(settings)
                self._reply_chain = build_reply_chain(settings)
                self._summary_chain = build_summary_chain(settings)
                logger.info("TriageAgent: 4 chains ready (llama3-70b-8192).")
            except Exception as e:
                logger.warning(f"Chain init failed: {e}")
                self._ready = False
        else:
            logger.warning("GROQ_API_KEY not set — using rule-based fallback.")

    def process(
        self,
        subject: str,
        body: str,
        predicted_category: str,
        predicted_priority: str,
    ) -> dict:
        faq_answer = search_faq(f"{subject} {body}")

        if self._ready:
            try:
                return self._run_chains(subject, body, predicted_category, predicted_priority, faq_answer)
            except Exception as e:
                logger.warning(f"Chain execution error: {e} — falling back.")

        return self._rule_based_fallback(subject, body, predicted_category, predicted_priority, faq_answer)

    # ------------------------------------------------------------------ #

    def _run_chains(self, subject, body, predicted_category, predicted_priority, faq_answer) -> dict:

        # Chain 1 — sentiment
        s = self._sentiment_chain.invoke({"subject": subject[:200], "body": body[:400]})
        sentiment = s.get("sentiment", "neutral")
        frustration_score = int(s.get("frustration_score", 0))
        urgency_signals = s.get("urgency_signals", [])
        churn_risk = s.get("churn_risk", "low")

        # Chain 2 — classification validation
        c = self._classification_chain.invoke({
            "subject": subject[:200], "body": body[:400],
            "predicted_category": predicted_category,
            "predicted_priority": predicted_priority,
        })
        category = c.get("category", predicted_category)
        priority = c.get("priority", predicted_priority)
        confidence_label = c.get("confidence_label", "medium")
        reasoning = c.get("reasoning", "")

        # Chain 3 — auto-reply (informed by sentiment)
        r = self._reply_chain.invoke({
            "subject": subject[:200], "body": body[:400],
            "category": category, "priority": priority,
            "sentiment": sentiment, "frustration_score": frustration_score,
            "faq_answer": faq_answer or "No direct FAQ match.",
        })
        auto_reply = r.get("auto_reply", "")
        reply_tone = r.get("tone", "informative")

        # Chain 4 — ops summary (informed by churn risk + reasoning)
        o = self._summary_chain.invoke({
            "subject": subject[:200], "body": body[:400],
            "category": category, "priority": priority,
            "reasoning": reasoning, "churn_risk": churn_risk,
        })

        return {
            "category": category,
            "priority": priority,
            "confidence_label": confidence_label,
            "reasoning": reasoning,
            "auto_reply": auto_reply,
            "reply_tone": reply_tone,
            "summary": o.get("summary", ""),
            "suggested_action": o.get("suggested_action", ""),
            "escalation_note": o.get("escalation_note", "none"),
            "estimated_resolution_time": o.get("estimated_resolution_time", ""),
            "sentiment": sentiment,
            "frustration_score": frustration_score,
            "urgency_signals": urgency_signals,
            "churn_risk": churn_risk,
            "faq_match": bool(faq_answer),
            "faq_answer": faq_answer,
        }

    def _rule_based_fallback(self, subject, body, category, priority, faq_answer) -> dict:
        text = f"{subject} {body}".lower()
        angry = ["furious", "ridiculous", "unacceptable", "terrible", "worst", "angry"]
        frustrated = ["again", "still", "broken", "always", "never works", "frustrated", "disappointed"]
        urgent_kw = ["urgent", "asap", "critical", "emergency", "immediately"]
        frustration_score = min(sum(2 for w in angry if w in text) + sum(1 for w in frustrated if w in text), 10)
        sentiment = "angry" if frustration_score >= 6 else "frustrated" if frustration_score >= 3 else "neutral"
        urgency_signals = [w for w in urgent_kw if w in text][:3]
        churn_risk = "high" if frustration_score >= 6 else "medium" if frustration_score >= 3 else "low"

        if faq_answer:
            reply = f"Thank you for reaching out!\n\n{faq_answer}\n\nIf this doesn't resolve your issue, our team will follow up within 24 hours."
        else:
            reply = {
                "billing": "Thank you for your billing inquiry. Our billing team will review your account and respond within 1 business day.",
                "technical": "Thanks for reporting this. Our engineering team has been notified and is investigating.",
                "feature_request": "Thank you for your suggestion! We've logged it and our product team will review it.",
                "abuse": "Thank you for reporting this. Our Trust & Safety team will investigate immediately.",
                "urgent": "We've received your urgent request and are treating it as our top priority. Someone will contact you within 30 minutes.",
                "general": "Thank you for contacting us. A member of our support team will respond within 24 hours.",
            }.get(category, "Thank you for contacting us. We'll respond within 24 hours.")

        return {
            "category": category, "priority": priority,
            "confidence_label": "medium",
            "reasoning": f"Classified as {category} based on keyword matching.",
            "auto_reply": reply,
            "reply_tone": "empathetic" if frustration_score >= 3 else "informative",
            "summary": f"{category.replace('_',' ').title()} ticket — {priority} priority.",
            "suggested_action": "Review and respond within SLA.",
            "escalation_note": "none",
            "estimated_resolution_time": {"P1": "30 minutes", "P2": "1 business day", "P3": "3 business days"}.get(priority, "1 business day"),
            "sentiment": sentiment,
            "frustration_score": frustration_score,
            "urgency_signals": urgency_signals,
            "churn_risk": churn_risk,
            "faq_match": bool(faq_answer),
            "faq_answer": faq_answer,
        }

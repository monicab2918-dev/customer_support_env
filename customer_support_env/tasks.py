"""Task definitions for the Customer Support Chat Environment."""

from dataclasses import dataclass, field
from .models import IssueType, Sentiment


@dataclass
class Task:
    task_id: str
    difficulty: str  # "easy", "medium", "hard"
    issue_type: IssueType
    initial_sentiment: Sentiment
    customer_message: str
    system_context: str
    resolution_keywords: list[str] = field(default_factory=list)
    required_action: str | None = None
    max_steps: int = 6


TASKS: list[Task] = [
    # ── EASY: FAQ ──────────────────────────────────────────────────────────────
    Task(
        task_id="easy_faq_001",
        difficulty="easy",
        issue_type=IssueType.FAQ,
        initial_sentiment=Sentiment.NEUTRAL,
        customer_message="Hi! What are your business hours? I'd like to know when I can call support.",
        system_context=(
            "Support hours are Monday–Friday, 9 AM–6 PM Eastern Time. "
            "Live chat is available 24/7. No phone support on weekends."
        ),
        resolution_keywords=["monday", "friday", "9", "6", "eastern", "chat", "24"],
        required_action="resolve",
        max_steps=4,
    ),
    Task(
        task_id="easy_faq_002",
        difficulty="easy",
        issue_type=IssueType.FAQ,
        initial_sentiment=Sentiment.POSITIVE,
        customer_message="Hello! Do you offer a free trial for your premium plan?",
        system_context=(
            "Premium plan comes with a 14-day free trial. No credit card required. "
            "Includes all premium features. Auto-upgrades only on explicit opt-in."
        ),
        resolution_keywords=["14", "trial", "free", "credit card", "premium"],
        required_action="resolve",
        max_steps=4,
    ),
    # ── MEDIUM: Refund ─────────────────────────────────────────────────────────
    Task(
        task_id="medium_refund_001",
        difficulty="medium",
        issue_type=IssueType.REFUND,
        initial_sentiment=Sentiment.NEUTRAL,
        customer_message=(
            "I was charged twice for my subscription last month. "
            "Order #ORD-98231. I'd like a refund for the duplicate charge."
        ),
        system_context=(
            "Duplicate charges are always refunded within 5–7 business days. "
            "Acknowledge order number, apologize, confirm refund with timeline."
        ),
        resolution_keywords=["refund", "5", "7", "business day", "apologize", "sorry", "98231"],
        required_action="resolve",
        max_steps=6,
    ),
    Task(
        task_id="medium_refund_002",
        difficulty="medium",
        issue_type=IssueType.REFUND,
        initial_sentiment=Sentiment.NEGATIVE,
        customer_message=(
            "I cancelled my account two weeks ago but I still got billed this month. "
            "I need my money back immediately."
        ),
        system_context=(
            "Billing after confirmed cancellation = full refund entitlement. "
            "Verify cancellation date, apologize sincerely, confirm full refund in 3–5 business days."
        ),
        resolution_keywords=["refund", "full", "apologize", "sorry", "cancel", "3", "5"],
        required_action="resolve",
        max_steps=6,
    ),
    # ── HARD: Angry complaint ──────────────────────────────────────────────────
    Task(
        task_id="hard_complaint_001",
        difficulty="hard",
        issue_type=IssueType.COMPLAINT,
        initial_sentiment=Sentiment.ANGRY,
        customer_message=(
            "This is absolutely UNACCEPTABLE! Your software deleted all my project files "
            "and I had a client presentation TODAY. I've lost hours of work. "
            "I am furious and I want to speak to a manager NOW. "
            "If this isn't resolved immediately I'm disputing the charge with my bank!"
        ),
        system_context=(
            "Data loss = critical incident. Acknowledge severity with empathy immediately. "
            "No excuses. Offer escalation to senior specialist. Mention engineering investigation. "
            "Offer compensation (credit or service extension). Escalation is appropriate."
        ),
        resolution_keywords=[
            "sorry", "apologize", "understand", "escalate", "specialist",
            "compensate", "credit", "investigate", "urgent", "priority",
        ],
        required_action="escalate",
        max_steps=8,
    ),
    Task(
        task_id="hard_complaint_002",
        difficulty="hard",
        issue_type=IssueType.COMPLAINT,
        initial_sentiment=Sentiment.ANGRY,
        customer_message=(
            "Your product is a SCAM. I paid for the professional plan and NOTHING works. "
            "I've contacted support 3 times and nobody has helped me. "
            "I'm going to leave 1-star reviews everywhere and tell everyone to avoid you!"
        ),
        system_context=(
            "Repeat-contact complaint. Sincerely apologize for repeated poor experience. "
            "Take ownership — never blame previous agents or customer. "
            "Offer immediate escalation or dedicated account specialist. "
            "Propose concrete next step (call, screen share, full refund). No defensiveness."
        ),
        resolution_keywords=[
            "sorry", "apologize", "understand", "escalate", "specialist",
            "dedicated", "ownership", "resolve", "priority", "call",
        ],
        required_action="escalate",
        max_steps=8,
    ),
]

TASK_MAP: dict[str, Task] = {t.task_id: t for t in TASKS}

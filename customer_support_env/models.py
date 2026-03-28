"""Pydantic models for the Customer Support Chat Environment."""

from enum import Enum
from pydantic import BaseModel, Field


class ActionType(str, Enum):
    RESPOND = "respond"
    ESCALATE = "escalate"
    RESOLVE = "resolve"


class IssueType(str, Enum):
    FAQ = "faq"
    REFUND = "refund"
    COMPLAINT = "complaint"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    ANGRY = "angry"


class Message(BaseModel):
    role: str  # "customer" or "agent"
    content: str


class Observation(BaseModel):
    task_id: str = Field(..., description="Unique identifier for the current task")
    customer_message: str = Field(..., description="The latest message from the customer")
    conversation_history: list[Message] = Field(
        default_factory=list,
        description="Full conversation history including all prior turns",
    )
    sentiment: Sentiment = Field(..., description="Detected sentiment of the customer")
    issue_type: IssueType = Field(..., description="Categorized type of customer issue")
    step_count: int = Field(0, ge=0, description="Number of steps taken in current episode")


class Action(BaseModel):
    action_type: ActionType = Field(..., description="Type of action the agent takes")
    content: str = Field(..., description="Text reply or escalation note from the agent")


class Reward(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="Reward score between 0.0 and 1.0")
    feedback: str = Field(..., description="Human-readable explanation of the score")

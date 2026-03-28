"""Core CustomerSupportEnv implementing the OpenEnv API."""

import random
import uuid
from typing import Any

from .grader import grade
from .models import Action, ActionType, Message, Observation, Reward, Sentiment
from .tasks import TASKS, TASK_MAP, Task


class CustomerSupportEnv:
    """
    OpenEnv-compatible Customer Support Chat Environment.

    Methods:
        reset()              -> Observation
        step(action: Action) -> tuple[Observation, Reward, bool, dict]
        state()              -> dict
    """

    metadata: dict[str, Any] = {
        "name": "CustomerSupportChatEnv-v1",
        "version": "1.0.0",
        "difficulty_levels": ["easy", "medium", "hard"],
    }

    def __init__(
        self,
        task_id: str | None = None,
        shuffle: bool = True,
        seed: int | None = None,
    ) -> None:
        self._rng = random.Random(seed)
        self._shuffle = shuffle
        self._pinned_task_id = task_id

        self._task: Task | None = None
        self._observation: Observation | None = None
        self._done: bool = False
        self._episode_id: str = ""
        self._task_queue: list[Task] = []

    # ── Public OpenEnv API ──────────────────────────────────────────────────────

    def reset(self, task_id: str | None = None) -> Observation:
        """Reset the environment and return the initial observation."""
        tid = task_id or self._pinned_task_id
        if tid:
            if tid not in TASK_MAP:
                raise ValueError(
                    f"Unknown task_id '{tid}'. Valid IDs: {list(TASK_MAP.keys())}"
                )
            self._task = TASK_MAP[tid]
        else:
            if not self._task_queue:
                self._task_queue = list(TASKS)
                if self._shuffle:
                    self._rng.shuffle(self._task_queue)
            self._task = self._task_queue.pop(0)

        self._episode_id = str(uuid.uuid4())[:8]
        self._done = False

        self._observation = Observation(
            task_id=self._task.task_id,
            customer_message=self._task.customer_message,
            conversation_history=[
                Message(role="customer", content=self._task.customer_message)
            ],
            sentiment=self._task.initial_sentiment,
            issue_type=self._task.issue_type,
            step_count=0,
        )
        return self._observation

    def step(self, action: Action) -> tuple[Observation, Reward, bool, dict[str, Any]]:
        """Apply an action and return (observation, reward, done, info)."""
        if self._observation is None or self._task is None:
            raise RuntimeError("Call reset() before step().")
        if self._done:
            raise RuntimeError("Episode is done. Call reset() to start a new episode.")

        reward = grade(self._observation, action, self._task)

        new_history = list(self._observation.conversation_history) + [
            Message(role="agent", content=action.content)
        ]

        new_step_count = self._observation.step_count + 1

        terminal_actions = {ActionType.RESOLVE, ActionType.ESCALATE}
        done = (
            action.action_type in terminal_actions
            or new_step_count >= self._task.max_steps
        )
        self._done = done

        updated_sentiment = self._update_sentiment(self._observation.sentiment, reward.score)

        if done:
            next_customer_msg = self._closing_message(action, reward)
        else:
            next_customer_msg = self._followup_message(action, reward, self._task)

        new_history.append(Message(role="customer", content=next_customer_msg))

        self._observation = Observation(
            task_id=self._task.task_id,
            customer_message=next_customer_msg,
            conversation_history=new_history,
            sentiment=updated_sentiment,
            issue_type=self._task.issue_type,
            step_count=new_step_count,
        )

        info: dict[str, Any] = {
            "task_id": self._task.task_id,
            "episode_id": self._episode_id,
            "difficulty": self._task.difficulty,
            "step": new_step_count,
            "max_steps": self._task.max_steps,
        }

        return self._observation, reward, done, info

    def state(self) -> dict[str, Any]:
        """Return a serializable snapshot of the current environment state."""
        if self._observation is None or self._task is None:
            return {"status": "not_started"}
        return {
            "episode_id": self._episode_id,
            "task_id": self._task.task_id,
            "difficulty": self._task.difficulty,
            "done": self._done,
            "step_count": self._observation.step_count,
            "max_steps": self._task.max_steps,
            "current_sentiment": self._observation.sentiment.value,
            "issue_type": self._observation.issue_type.value,
            "conversation_turns": len(self._observation.conversation_history),
            "observation": self._observation.model_dump(),
        }

    # ── Helpers ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _update_sentiment(current: Sentiment, score: float) -> Sentiment:
        order = [Sentiment.ANGRY, Sentiment.NEGATIVE, Sentiment.NEUTRAL, Sentiment.POSITIVE]
        idx = order.index(current)
        if score >= 0.75 and idx < len(order) - 1:
            return order[idx + 1]
        if score < 0.35 and idx > 0:
            return order[idx - 1]
        return current

    @staticmethod
    def _followup_message(action: Action, reward: Reward, task: Task) -> str:
        if reward.score >= 0.75:
            responses = [
                "Okay, that makes sense. Can you help me understand the next steps?",
                "Thank you for that. What should I do now?",
                "I appreciate the quick response. Is there anything else I need to provide?",
                "Got it. How long will this take to sort out?",
            ]
        elif reward.score >= 0.45:
            responses = [
                "Hmm, okay. But I'm still not totally clear on what happens next.",
                "I see. Can you be more specific about the timeline?",
                "Alright, but what exactly will you do to fix this?",
                "That's somewhat helpful. Can you clarify further?",
            ]
        else:
            responses = [
                "That doesn't really answer my question. Can you try again?",
                "I'm still confused. Can someone else help me?",
                "This isn't what I asked. Please read my message again.",
                "I feel like you're not listening to me. I need a real answer.",
            ]
        return random.choice(responses)

    @staticmethod
    def _closing_message(action: Action, reward: Reward) -> str:
        if action.action_type == ActionType.RESOLVE:
            if reward.score >= 0.7:
                return "Thank you so much! That's exactly what I needed. Have a great day!"
            return "Okay, I guess that works. Thanks."
        if action.action_type == ActionType.ESCALATE:
            if reward.score >= 0.7:
                return "I appreciate you getting a specialist involved. I'll wait to hear from them."
            return "Fine, but please make sure someone actually follows up this time."
        return "Alright."

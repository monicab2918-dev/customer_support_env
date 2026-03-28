"""Tests for the Customer Support Chat Environment."""

import pytest
from customer_support_env import CustomerSupportEnv, Action, ActionType, Observation, Reward
from customer_support_env.grader import grade
from customer_support_env.tasks import TASK_MAP


class TestReset:
    def test_reset_returns_observation(self):
        env = CustomerSupportEnv(shuffle=False)
        obs = env.reset()
        assert isinstance(obs, Observation)
        assert obs.step_count == 0
        assert obs.customer_message
        assert obs.task_id

    def test_reset_specific_task(self):
        env = CustomerSupportEnv()
        obs = env.reset(task_id="easy_faq_001")
        assert obs.task_id == "easy_faq_001"

    def test_reset_invalid_task_raises(self):
        env = CustomerSupportEnv()
        with pytest.raises(ValueError):
            env.reset(task_id="nonexistent_task")

    def test_reset_cycles_all_tasks(self):
        env = CustomerSupportEnv(shuffle=False)
        ids = set()
        for _ in range(6):
            obs = env.reset()
            ids.add(obs.task_id)
            env.step(Action(
                action_type=ActionType.RESOLVE,
                content="Thank you for reaching out! Your issue has been fully resolved. "
                        "Please let us know if there is anything else we can help you with."
            ))
        assert len(ids) == 6


class TestStep:
    def setup_method(self):
        self.env = CustomerSupportEnv(shuffle=False)
        self.env.reset(task_id="easy_faq_001")

    def test_step_returns_four_tuple(self):
        action = Action(
            action_type=ActionType.RESPOND,
            content="Thank you for reaching out! Our support is available Monday through "
                    "Friday, 9 AM to 6 PM Eastern Time. Live chat is available 24/7."
        )
        result = self.env.step(action)
        assert len(result) == 4
        obs, reward, done, info = result
        assert isinstance(obs, Observation)
        assert isinstance(reward, Reward)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_resolve_ends_episode(self):
        action = Action(
            action_type=ActionType.RESOLVE,
            content="Our hours are Monday–Friday 9 AM–6 PM Eastern. "
                    "Live chat is available 24/7. Happy to help!"
        )
        _, _, done, _ = self.env.step(action)
        assert done is True

    def test_escalate_ends_episode(self):
        env = CustomerSupportEnv()
        env.reset(task_id="hard_complaint_001")
        action = Action(
            action_type=ActionType.ESCALATE,
            content="I sincerely apologize for this urgent situation. "
                    "I am escalating this to a senior specialist immediately."
        )
        _, _, done, _ = env.step(action)
        assert done is True

    def test_step_after_done_raises(self):
        action = Action(action_type=ActionType.RESOLVE, content="Resolved. Thank you for contacting us.")
        self.env.step(action)
        with pytest.raises(RuntimeError, match="Episode is done"):
            self.env.step(action)

    def test_step_increments_count(self):
        action = Action(
            action_type=ActionType.RESPOND,
            content="Thank you for reaching out. Let me look into this for you right away."
        )
        obs, _, _, _ = self.env.step(action)
        assert obs.step_count == 1

    def test_step_before_reset_raises(self):
        fresh_env = CustomerSupportEnv()
        with pytest.raises(RuntimeError, match="reset()"):
            fresh_env.step(Action(action_type=ActionType.RESPOND, content="Hello there."))

    def test_conversation_history_grows(self):
        env = CustomerSupportEnv()
        obs = env.reset(task_id="medium_refund_001")
        initial_len = len(obs.conversation_history)
        action = Action(
            action_type=ActionType.RESPOND,
            content="I am sorry to hear about the duplicate charge on order #ORD-98231. "
                    "Let me look into this for you right away."
        )
        obs, _, _, _ = env.step(action)
        assert len(obs.conversation_history) == initial_len + 2  # agent + customer follow-up


class TestState:
    def test_state_before_reset(self):
        env = CustomerSupportEnv()
        s = env.state()
        assert s["status"] == "not_started"

    def test_state_after_reset(self):
        env = CustomerSupportEnv(shuffle=False)
        env.reset()
        s = env.state()
        assert "task_id" in s
        assert s["done"] is False
        assert s["step_count"] == 0

    def test_state_is_json_serializable(self):
        import json
        env = CustomerSupportEnv(shuffle=False)
        env.reset()
        json.dumps(env.state())  # must not raise


class TestGrader:
    def _make_obs(self, task_id="easy_faq_001"):
        env = CustomerSupportEnv()
        return env.reset(task_id=task_id)

    def test_score_in_valid_range(self):
        obs = self._make_obs()
        task = TASK_MAP["easy_faq_001"]
        action = Action(
            action_type=ActionType.RESOLVE,
            content="Our support is available Monday through Friday, 9 AM to 6 PM Eastern. "
                    "Live chat is available 24/7."
        )
        reward = grade(obs, action, task)
        assert 0.0 <= reward.score <= 1.0

    def test_good_response_scores_high(self):
        obs = self._make_obs()
        task = TASK_MAP["easy_faq_001"]
        action = Action(
            action_type=ActionType.RESOLVE,
            content="Thank you for reaching out! Our support team is available Monday through Friday, "
                    "9 AM to 6 PM Eastern Time. Live chat is available 24/7 for your convenience. "
                    "Happy to help with anything else!"
        )
        reward = grade(obs, action, task)
        assert reward.score >= 0.65

    def test_short_response_scores_low(self):
        obs = self._make_obs()
        task = TASK_MAP["easy_faq_001"]
        action = Action(action_type=ActionType.RESPOND, content="ok")
        reward = grade(obs, action, task)
        assert reward.score <= 0.15

    def test_rude_response_penalized(self):
        obs = self._make_obs()
        task = TASK_MAP["easy_faq_001"]
        action = Action(
            action_type=ActionType.RESPOND,
            content="Obviously it is your fault. We cannot help you. Just read the FAQ.",
        )
        reward = grade(obs, action, task)
        assert reward.score < 0.5

    def test_reward_contains_feedback(self):
        obs = self._make_obs()
        task = TASK_MAP["easy_faq_001"]
        action = Action(
            action_type=ActionType.RESOLVE,
            content="Monday to Friday 9 AM to 6 PM Eastern. Live chat available 24/7."
        )
        reward = grade(obs, action, task)
        assert len(reward.feedback) > 10

    def test_wrong_action_type_penalized(self):
        obs = self._make_obs("hard_complaint_001")
        task = TASK_MAP["hard_complaint_001"]
        content = (
            "I sincerely apologize for this urgent situation. I am escalating to a specialist "
            "immediately to investigate and compensate you with account credit."
        )
        reward_correct = grade(obs, Action(action_type=ActionType.ESCALATE, content=content), task)
        reward_wrong = grade(obs, Action(action_type=ActionType.RESOLVE, content=content), task)
        assert reward_correct.score > reward_wrong.score


class TestFullEpisodes:
    def test_easy_faq_episode(self):
        env = CustomerSupportEnv()
        env.reset(task_id="easy_faq_001")
        action = Action(
            action_type=ActionType.RESOLVE,
            content=(
                "Thank you for your question! Our support team is available Monday through Friday, "
                "9 AM to 6 PM Eastern Time. Live chat is also available 24/7. "
                "Is there anything else I can help you with?"
            ),
        )
        _, reward, done, info = env.step(action)
        assert done is True
        assert reward.score > 0.5
        assert info["difficulty"] == "easy"

    def test_medium_refund_episode(self):
        env = CustomerSupportEnv()
        env.reset(task_id="medium_refund_001")
        action = Action(
            action_type=ActionType.RESOLVE,
            content=(
                "I am so sorry about the duplicate charge on order #ORD-98231! "
                "I have processed your full refund and it will appear within 5 to 7 business days. "
                "Please accept our sincere apologies for this inconvenience."
            ),
        )
        _, reward, done, _ = env.step(action)
        assert done is True
        assert reward.score >= 0.5

    def test_hard_complaint_escalation(self):
        env = CustomerSupportEnv()
        env.reset(task_id="hard_complaint_001")
        action = Action(
            action_type=ActionType.ESCALATE,
            content=(
                "I sincerely apologize for this terrible experience. Losing your project files "
                "before a client presentation is absolutely unacceptable and I understand the urgency. "
                "I am escalating this to our senior technical specialist immediately as top priority. "
                "Our engineering team will investigate this incident and we will compensate you with "
                "account credit for this disruption. Someone will contact you within the hour."
            ),
        )
        _, reward, done, _ = env.step(action)
        assert done is True
        assert reward.score >= 0.5

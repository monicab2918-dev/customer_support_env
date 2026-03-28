#!/usr/bin/env python3
"""
Baseline script — Customer Support Chat Environment.

Uses the OpenAI API to run an AI agent through all tasks and prints scores.

Usage (Windows PowerShell):
    $env:OPENAI_API_KEY = "sk-your-key-here"
    python baseline.py
    python baseline.py --task-id easy_faq_001 --verbose
    python baseline.py --model gpt-4o --verbose

Usage (Mac / Linux):
    export OPENAI_API_KEY=sk-your-key-here
    python baseline.py
    python baseline.py --task-id easy_faq_001 --verbose
    python baseline.py --model gpt-4o --verbose
"""

import argparse
import json
import os
import sys

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed.\nRun: pip install openai", file=sys.stderr)
    sys.exit(1)

from customer_support_env import CustomerSupportEnv, Action, ActionType
from customer_support_env.tasks import TASKS

# ── System prompt ───────────────────────────────────────────────────────────────
AGENT_SYSTEM_PROMPT = """You are a professional customer support agent for a SaaS company.
Your goal is to resolve customer issues efficiently, empathetically, and accurately.

Guidelines:
- Always greet the customer and acknowledge their concern.
- Use empathetic, polite language at all times.
- For simple FAQ questions: answer directly and resolve.
- For refund requests: acknowledge, apologize, confirm refund, provide timeline, then resolve.
- For angry complaints: de-escalate with empathy, never make excuses, then escalate to a specialist.
- Never be dismissive, rude, or vague.

You MUST respond with a JSON object in exactly this format:
{
  "action_type": "respond" | "escalate" | "resolve",
  "content": "<your full reply to the customer>"
}

action_type rules:
  "respond"  — continue conversation (ask for info or provide partial help)
  "resolve"  — issue is fully resolved (FAQ answers, confirmed refunds)
  "escalate" — situation needs a senior agent or manager

Respond ONLY with the JSON object. No markdown, no preamble, no explanation outside the JSON.
"""


def build_user_prompt(observation) -> str:
    history_text = ""
    for msg in observation.conversation_history:
        role = "Customer" if msg.role == "customer" else "Agent"
        history_text += f"{role}: {msg.content}\n"

    return (
        f"=== Customer Support Ticket ===\n"
        f"Task ID       : {observation.task_id}\n"
        f"Issue Type    : {observation.issue_type.value}\n"
        f"Sentiment     : {observation.sentiment.value}\n"
        f"Step          : {observation.step_count}\n\n"
        f"=== Conversation History ===\n{history_text}\n"
        f"=== Latest Customer Message ===\n{observation.customer_message}\n\n"
        f"Respond now with a JSON object."
    )


def call_agent(client: OpenAI, model: str, observation) -> Action:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(observation)},
        ],
        temperature=0.3,
        max_tokens=512,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    data = json.loads(raw)

    action_type_str = data.get("action_type", "respond").lower()
    try:
        action_type = ActionType(action_type_str)
    except ValueError:
        action_type = ActionType.RESPOND

    return Action(
        action_type=action_type,
        content=data.get("content", ""),
    )


def run_episode(env, client, model, task_id, verbose) -> dict:
    obs = env.reset(task_id=task_id)

    if verbose:
        print(f"\n{'=' * 65}")
        print(f"  Task   : {task_id}")
        print(f"  Customer: {obs.customer_message[:80]}{'...' if len(obs.customer_message) > 80 else ''}")
        print(f"{'=' * 65}")

    episode_scores = []
    step = 0

    while True:
        action = call_agent(client, model, obs)

        if verbose:
            print(f"\n  [Step {step + 1}] Agent ({action.action_type.value.upper()}):")
            print(f"  {action.content}")

        obs, reward, done, info = env.step(action)
        episode_scores.append(reward.score)

        if verbose:
            print(f"  → Score : {reward.score:.3f}")
            print(f"  → Feedback: {reward.feedback[:100]}...")
            if not done:
                print(f"\n  Customer: {obs.customer_message}")

        step += 1
        if done:
            break

    return {
        "task_id": task_id,
        "steps": step,
        "scores": episode_scores,
        "final_score": episode_scores[-1] if episode_scores else 0.0,
        "avg_score": sum(episode_scores) / len(episode_scores) if episode_scores else 0.0,
    }


def print_summary(results: list[dict]) -> None:
    print(f"\n{'=' * 70}")
    print("  BASELINE RESULTS SUMMARY")
    print(f"{'=' * 70}")
    print(f"  {'Task ID':<30} {'Steps':>5} {'Avg':>8} {'Final':>8}")
    print(f"  {'-' * 60}")

    for r in results:
        print(
            f"  {r['task_id']:<30} {r['steps']:>5} "
            f"{r['avg_score']:>8.3f} {r['final_score']:>8.3f}"
        )

    all_finals = [r["final_score"] for r in results]
    overall = sum(all_finals) / len(all_finals) if all_finals else 0.0
    print(f"  {'-' * 60}")
    print(f"  {'OVERALL AVERAGE':<30} {'':>5} {'':>8} {overall:>8.3f}")
    print(f"{'=' * 70}")

    by_diff: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}
    for r in results:
        for d in by_diff:
            if r["task_id"].startswith(d):
                by_diff[d].append(r["final_score"])

    print("\n  Score by difficulty:")
    for diff, scores in by_diff.items():
        if scores:
            print(f"    {diff.capitalize():8s}: {sum(scores)/len(scores):.3f}  (n={len(scores)})")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Baseline OpenAI agent for the Customer Support Chat Environment."
    )
    parser.add_argument("--task-id", type=str, default=None,
                        help="Run a single task by ID (default: run all tasks).")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="OpenAI model to use (default: gpt-4o-mini).")
    parser.add_argument("--verbose", action="store_true",
                        help="Print full conversation turns and scores.")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print(
            "\nERROR: OPENAI_API_KEY is not set.\n"
            "\nWindows PowerShell:\n"
            '  $env:OPENAI_API_KEY = "sk-your-key-here"\n'
            "\nMac / Linux:\n"
            "  export OPENAI_API_KEY=sk-your-key-here\n",
            file=sys.stderr,
        )
        sys.exit(1)

    client = OpenAI(api_key=api_key)
    env = CustomerSupportEnv(shuffle=False)

    task_ids = [args.task_id] if args.task_id else [t.task_id for t in TASKS]

    print(f"\n  Running {len(task_ids)} task(s) | model: {args.model}")

    results = []
    for tid in task_ids:
        try:
            result = run_episode(env, client, args.model, tid, args.verbose)
            results.append(result)
            if not args.verbose:
                print(f"  ✓ {tid:<30} final={result['final_score']:.3f}")
        except Exception as exc:
            print(f"  ✗ ERROR on task {tid}: {exc}", file=sys.stderr)
            results.append({"task_id": tid, "steps": 0, "scores": [],
                            "final_score": 0.0, "avg_score": 0.0})

    print_summary(results)


if __name__ == "__main__":
    main()

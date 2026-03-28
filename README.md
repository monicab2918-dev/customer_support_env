# Customer Support Chat Environment

An **OpenEnv-compatible** simulation where an AI agent handles customer support queries
across three difficulty levels. Built with Pydantic v2, a deterministic grader, and an
OpenAI baseline agent.

---

## Quick Start

### Step 1 — Download & unzip

Unzip the project folder. You should have:

```
customer_support_env/
├── customer_support_env/   ← Python package
├── tests/
├── baseline.py
├── pyproject.toml
├── requirements.txt
├── openenv.yaml
├── Dockerfile
└── README.md
```

### Step 2 — Open a terminal in the project folder

**Windows:** Open PowerShell and `cd` into the folder:
```powershell
cd "C:\Users\YourName\Downloads\customer_support_env"
```

**Mac / Linux:**
```bash
cd ~/Downloads/customer_support_env
```

---

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

> `pip install -e .` makes the `customer_support_env` package importable from anywhere.
> You only need to run this once.

---

### Step 4 — Set your OpenAI API key

**Windows PowerShell:**
```powershell
$env:OPENAI_API_KEY = "sk-your-actual-key-here"
```

**Mac / Linux:**
```bash
export OPENAI_API_KEY=sk-your-actual-key-here
```

---

### Step 5 — Run the baseline

```bash
# Run all 6 tasks (quiet summary)
python baseline.py

# Run all tasks with full conversation output
python baseline.py --verbose

# Run a single task
python baseline.py --task-id easy_faq_001 --verbose

# Use GPT-4o instead of the default gpt-4o-mini
python baseline.py --model gpt-4o --verbose
```

---

### Run tests (optional)

```bash
pip install pytest
pytest tests/ -v
```

---

### Run via Docker (optional)

```bash
docker build -t customer-support-env .

# Windows PowerShell
docker run --rm -e OPENAI_API_KEY=$env:OPENAI_API_KEY customer-support-env python baseline.py --verbose

# Mac / Linux
docker run --rm -e OPENAI_API_KEY=$OPENAI_API_KEY customer-support-env python baseline.py --verbose
```

---

## Available Task IDs

| Task ID | Difficulty | Issue |
|---|---|---|
| `easy_faq_001` | Easy | Business hours FAQ |
| `easy_faq_002` | Easy | Free trial FAQ |
| `medium_refund_001` | Medium | Duplicate charge refund |
| `medium_refund_002` | Medium | Billed after cancellation |
| `hard_complaint_001` | Hard | Data loss, furious customer |
| `hard_complaint_002` | Hard | Repeat-contact angry complaint |

---

## OpenEnv API

```python
from customer_support_env import CustomerSupportEnv, Action, ActionType

env = CustomerSupportEnv()

# Reset — returns initial Observation
obs = env.reset(task_id="medium_refund_001")
print(obs.customer_message)

# Step — submit an action
action = Action(
    action_type=ActionType.RESOLVE,
    content="I'm so sorry about the duplicate charge on order #ORD-98231! "
            "Your refund will be processed within 5–7 business days."
)
obs, reward, done, info = env.step(action)
print(f"Score: {reward.score:.3f}")
print(f"Feedback: {reward.feedback}")

# State — serializable snapshot
print(env.state())
```

---

## Grading (Deterministic)

| Dimension | Weight | What it measures |
|---|---|---|
| Correctness | 40% | Task keywords matched + correct action type |
| Politeness | 35% | Empathetic language; penalizes rude phrases |
| Relevance | 25% | On-topic response for issue and action type |

**Penalties:**
- −0.02 per step beyond half of `max_steps`
- Score capped at 0.10 for responses under 20 characters

---

## Project Structure

```
customer_support_env/
├── customer_support_env/
│   ├── __init__.py     Public API
│   ├── env.py          CustomerSupportEnv (reset / step / state)
│   ├── models.py       Pydantic models (Observation, Action, Reward)
│   ├── tasks.py        All 6 task definitions
│   └── grader.py       Deterministic grader
├── tests/
│   └── test_env.py     Full pytest suite (20+ tests)
├── baseline.py         OpenAI GPT baseline agent
├── pyproject.toml      Package install config
├── requirements.txt
├── openenv.yaml        Environment manifest
├── Dockerfile
└── README.md
```

---

## Common Errors

| Error | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'customer_support_env'` | Run `pip install -e .` in the project folder |
| `'export' is not recognized` | You're in PowerShell — use `$env:OPENAI_API_KEY = "sk-..."` |
| `OPENAI_API_KEY is not set` | Set the key before running (see Step 4) |
| `openai package not installed` | Run `pip install -r requirements.txt` |

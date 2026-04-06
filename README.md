# RL AI Agent — OpenEnv Customer Support Triage

This repository implements a complete, real-world OpenEnv environment for **customer support triage**. The environment simulates tasks that humans regularly do in support operations: prioritizing tickets, routing to departments, and redacting PII.

## ✅ Requirements Covered
- Real-world task simulation (customer support triage)
- Full OpenEnv spec compliance (typed models, `step/reset/state`, `openenv.yaml`)
- 3 graded tasks (easy → medium → hard) with deterministic scorers
- Meaningful reward function with partial progress signals and penalties
- Baseline inference script (`inference.py`) using OpenAI client and required env vars
- Dockerfile and HF Space compatibility (tagged with `openenv`)
- Validation script provided

---

## Environment Summary
**Environment name:** `rl_ai_agent_support_triage`

The agent processes a small inbox of support tickets. Each task focuses on a different triage skill:

| Task | Difficulty | Objective |
|------|------------|-----------|
| `priority_triage_easy` | Easy | Assign priority: low / medium / high |
| `department_routing_medium` | Medium | Route to billing / tech_support / sales |
| `privacy_redaction_hard` | Hard | Redact PII with `<REDACTED>` |

---

## Action & Observation Spaces

### Observation (Pydantic `Observation`)
- `task_name`: current task
- `step`: current step index
- `remaining`: remaining tickets
- `ticket`: current ticket object (id, subject, body, tier, sla)
- `instructions`: task-specific instructions
- `valid_actions`: allowed labels or redaction format

### Action (Pydantic `Action`)
- `action_type`: one of `classify_priority`, `route_department`, `redact_text`, `done`
- `label`: optional string label for classification tasks
- `redacted_text`: optional string for redaction task

### Reward (Pydantic `Reward`)
- `value`: float in [0,1] per step
- `components`: dictionary with per-step scoring details

---

## Reward Design
- **Partial progress:** each correct ticket grants fractional reward.
- **Redaction score:** token-level match with expected redaction.
- **Penalties:** invalid actions or premature `done` incur negative reward.

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Running the Environment (Python)

```python
from rl_ai_agent.env import SupportTriageEnv, Action

env = SupportTriageEnv(task_name="priority_triage_easy")
obs = env.reset()
obs, reward, done, info = env.step(Action(action_type="classify_priority", label="high"))
```

---

## Running the Baseline Inference

```bash
export API_BASE_URL="https://router.huggingface.co/v1"
export MODEL_NAME="Qwen/Qwen2.5-72B-Instruct"
export HF_TOKEN="<your-hf-token>"
python inference.py
```

The script emits structured logs with `[START]`, `[STEP]`, `[END]` lines only.

**Expected baseline scores (deterministic, temperature=0):**
- priority_triage_easy: 0.67–1.00
- department_routing_medium: 0.50–1.00
- privacy_redaction_hard: 0.30–0.80

---

## Hugging Face Space / Docker

### Docker build
```bash
docker build -t rl-ai-agent .
docker run -p 7860:7860 rl-ai-agent
```

The app exposes:
- `GET /ping`
- `POST /reset`
- `POST /step`
- `GET /state`

### HF Space
This repo can be deployed as a **container Space**. The `Dockerfile` and `app.py` already comply.

---

## Validation

```bash
openenv validate
./scripts/validate-submission.sh https://<your-space>.hf.space
```

---

## Files
- `rl_ai_agent/env.py` — OpenEnv implementation
- `rl_ai_agent/tasks.py` — task definitions
- `rl_ai_agent/graders.py` — deterministic graders
- `inference.py` — baseline inference script
- `Dockerfile` — containerized runtime
- `openenv.yaml` — OpenEnv metadata

---

## Notes
- Environment variables required by evaluation:
  - `API_BASE_URL`
  - `MODEL_NAME`
  - `HF_TOKEN`
  - (optional) `LOCAL_IMAGE_NAME`

---

## License
MIT

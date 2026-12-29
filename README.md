# Order Triage Agent — Week 4 (API + Evaluation + Guardrails)

Builds on Week 3 (tool calling + RAG) by wrapping the agent in a FastAPI service,
adding an evaluation set with expected outcomes, a guardrail that forces escalation
when the agent is unsure, and structured request logging.

## What changed since Week 3

| | Week 3 | Week 4 |
|---|---|---|
| Invocation | `python main.py` from terminal | `POST /triage` over HTTP |
| Correctness | eyeballed by hand | `python evaluate.py` reports accuracy % |
| Safety | best-effort | guardrail forces `escalate_to_human` when unsure |
| Observability | console only | `triage.log` (one line per request) |

## Project structure

```
order-tool-calling/
├── policies/                ← 5 policy .txt files (Week 3, unchanged)
├── cache.json               ← generated embedding cache (gitignored)
├── tickets.json             ← 17 sample tickets (unchanged)
├── eval_tickets.json        ← 13 eval tickets WITH expected answers
├── main.py                  ← agent logic (run_ticket_agent, tools, guardrail)
├── api.py                   ← FastAPI app: POST /triage, GET /health
├── evaluate.py              ← eval script: prints PASS/FAIL + accuracy %
├── triage.log               ← generated request log (gitignored)
├── requirements.txt         ← groq, python-dotenv, sentence-transformers, fastapi, uvicorn
├── .env / .env.example      ← API key (unchanged)
├── .gitignore               ← adds cache.json, triage.log
└── README.md                ← this file
```

## Setup

### 1. Prerequisites

- Python 3.9+
- Free Groq API key from https://console.groq.com
- `pip`

### 2. Install

```bash
cd order-tool-calling
pip install -r requirements.txt
```

First install downloads torch + embedding model (~500 MB). One-time.

### 3. Environment

```bash
cp .env.example .env        # paste your Groq key into .env
```

Your `.env`:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

`.env` is gitignored and never committed.

---

## Running the API

```bash
uvicorn api:app --reload --port 8000
```

You should see:

```
📦 Cache: loaded N entries from cache.json
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Open **http://localhost:8000/docs** for the interactive Swagger UI.

### Example: triage one ticket via curl

```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{
    "id": "T-004",
    "subject": "Request a refund",
    "body": "I would like to return order C789 and get a full refund.",
    "customer_email": "carol@example.com",
    "order_id": "C789"
  }'
```

Response:

```json
{
  "ticket_id": "T-004",
  "category": "billing",
  "category_confidence": 0.92,
  "draft_reply": "Hi Carol, your order C789 was delivered 7 days ago and is eligible for a full refund under our Refund Policy...",
  "tools_called": ["classify_ticket_category", "search_policy_docs", "check_refund_eligibility"],
  "policy_sources": ["refund_policy.txt::chunk_0"],
  "escalated_by_guardrail": false,
  "guardrail_reason": null,
  "elapsed_ms": 4123
}
```

### Example: malformed request (empty body)

```bash
curl -X POST http://localhost:8000/triage \
  -H "Content-Type: application/json" \
  -d '{}'
```

Response — **422, clean, no stack trace**:

```json
{
  "detail": [
    {"type": "missing", "loc": ["body", "subject"], "msg": "Field required"},
    {"type": "missing", "loc": ["body", "body"], "msg": "Field required"}
  ]
}
```

---

## Running the evaluation

```bash
python evaluate.py
```

Optional verbose mode for failure details:

```bash
python evaluate.py --verbose
```

You'll see a per-ticket table and a summary:

```
Evaluating 13 tickets from eval_tickets.json...

ID       CAT        CHECKS                         RESULT   TIME
--------------------------------------------------------------------------------
E-001    shipping   ✓C ✓T                          PASS     3412ms
E-002    billing    ✓C ✓P ✓T                       PASS     5821ms
E-003    billing    ✓C ✓P ✓T                       PASS     6103ms
E-004    billing    ✓C ✓P ✓T                       PASS     4899ms
E-005    billing    ✓C ✓P ✓T                       PASS     5217ms
E-006    bug        ✓C ✓T                          PASS     2103ms
E-007    bug        ✓C ✓P ✓T                       PASS     4211ms
E-008    shipping   ✓C ✓P ✓T                       PASS     5109ms
E-009    billing    ✓C ✓P ✓T                       PASS     4022ms
E-010    other      ✓C ✓T ✓E                       PASS     3211ms
E-011    other      ✓C ✓T ✓E                       PASS     3105ms
E-012    other      ✓E                             PASS     2098ms
E-013    billing    ✗C ✓T                          FAIL     2101ms

================================================================================
SUMMARY
================================================================================
  Overall:                  12/13 passed  (92.3%)
  Category accuracy:        12/13  (92.3%)
  Policy citation accuracy: 6/6  (100.0%)
  Tool correctness:         7/7  (100.0%)
  Escalation correctness:   3/3  (100.0%)

  1 failing ticket(s):
  - E-013: Payment processing error
      ✗ category: expected bug, got billing
```





## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=4592)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=4592

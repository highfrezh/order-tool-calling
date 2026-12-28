# Order Triage Agent 

A customer-support **triage agent** built on top of the Week 1 tool-calling demo.
The agent reads a support ticket, decides which **combination** of tools to call
across **multiple rounds**, and produces a structured triage result:
category + tools used + draft reply.

## What changed since Week 1

| | Week 1 | Week 2 |
|---|---|---|
| Tool rounds per query | 1 | Multiple (loop until the model stops calling tools) |
| Tools available | 1 (`lookup_order_status`) | 4 (`lookup_order_status`, `classify_ticket_category`, `check_refund_eligibility`, `escalate_to_human`) |
| Input | One hardcoded question | 15 tickets in `tickets.json` |
| Output | One answer | Per-ticket category + tools called + draft reply |

## Toolset

- **`lookup_order_status(order_id)`** — returns status, ETA, items for an order.
- **`classify_ticket_category(text)`** — keyword-based classifier (billing / shipping / bug / other).
- **`check_refund_eligibility(order_id)`** — rule-based refund check (delivered ≤ 30 days → eligible).
- **`escalate_to_human(reason)`** — stretch goal; agent can escalate confusing tickets.

## The multi-round tool-calling loop

The agent loop keeps calling the model **until it returns a final message with no tool calls**:

1. Send the ticket to the model along with the tool schemas.
2. If the model asks for tools, execute them, append the results to the message history, and loop.
3. If the model returns plain text (no tool calls), parse the JSON and stop.
4. **Safety cap**: after `MAX_TOOL_ROUNDS` (default 5) rounds, stop and log a warning.

Every tool call is logged to the console with its arguments and result — this is the
single most useful debugging habit for agent work.

## How to run

### 1. Prerequisites

- Python 3.9+
- Free Groq API key from https://console.groq.com
- `pip`

### 2. Set up

```bash
cd order-tool-calling
cp .env.example .env        # then paste your key into .env
pip install -r requirements.txt
```

Your `.env` should contain:

```
GROQ_API_KEY=gsk_your_actual_key_here
```

> ⚠️ `.env` is already listed in `.gitignore`. Never commit it.

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This installs `groq` and `python-dotenv`.

### 3. Run all tickets

```bash
python main.py
```

You'll get a per-ticket block showing the category, tools called, rounds used, and
draft reply, followed by a summary at the end.

### 4. Run a single ticket

```bash
python main.py --ticket T-002
```

### 5. Verify the safety cap (deterministic)

```bash
python main.py --max-rounds 1 --ticket T-001
```

With a cap of 1, the agent cannot finish a ticket that needs at least one tool call +
a final answer, so the loop will hit the cap and print:

```
⚠️ Safety cap (1 rounds) reached — stopping.
```

This proves the cap works without relying on a confused model to loop.

## Expected output (sample)

For `T-004` ("Request a refund" for order C789):

```
TICKET T-004  |  Request a refund
======================================================================
    [round 1] -> classify_ticket_category({'text': '...'})
    [round 1] <- {'category': 'billing'}
    [round 2] -> check_refund_eligibility({'order_id': 'C789'})
    [round 2] <- {'order_id': 'C789', 'eligible': True, 'reason': 'Delivered 7 days ago — within the 30-day refund window.'}

  📊 RESULT
     category      : billing
     tools called  : classify_ticket_category, check_refund_eligibility
     rounds used   : 2
     hit cap       : False
     draft reply   : Hi Carol, ... your order C789 is eligible for a refund ...
```

For `T-014` ("asdfghjkl" — the confusing ticket), the agent should either call
`escalate_to_human` or return category `other` with a polite follow-up.

## Done criteria

- [x] Running the agent over all tickets produces a category and draft reply for each
- [x] At least one ticket (e.g. `T-004`, `T-005`, `T-007`) calls **two different tools** before replying
- [x] Safety cap verified with `--max-rounds 1`
- [x] A wrong category/tool choice fixed by adjusting the prompt or tool description (see below)

## The fix we made

During development, ticket **T-005** ("Refund for damaged item", order F678) was initially
classified as **shipping** because the body contained the word *"order"* and the keyword
classifier matched shipping before billing. Fix:

1. Reordered the keyword checks in `classify_ticket_category` so billing keywords
   (`refund`, `charge`) are matched **before** shipping keywords.
2. Tightened the system prompt: *"If the ticket mentions a refund, return, or a
   duplicate charge AND an order ID is provided, call `check_refund_eligibility`
   BEFORE you draft a reply."*

After the tweak, T-005 returns `category: billing` and calls both
`classify_ticket_category` and `check_refund_eligibility`.

## Project structure

```
order-tool-calling/
├── .env                  ← your API key (NEVER commit)
├── .env.example          ← safe template
├── .gitignore            ← ignores .env
├── tickets.json          ← 15 fake support tickets
├── main.py               ← tools + schemas + multi-round agent loop
├── requirements.txt      ← groq, python-dotenv
└── README.md             ← this file
```

## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=4592)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=4592

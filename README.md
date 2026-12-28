# Order Tool-Calling Assistant

A minimal demo of **LLM tool calling** using Groq's API and the `groq` Python SDK.

When you ask the assistant about an order, the model does not guess — it decides to
call a Python function you defined (`lookup_order_status`), your code executes that
function against a hardcoded fake database, and the model then writes a final answer
grounded in the real result.

---

## What is a tool call?

Normally an LLM can only reply with text. With **tool calling**, you give the model a
menu of Python functions it is allowed to invoke. When the model decides a tool is
needed, it returns a structured request like:

```json
{"name": "lookup_order_status", "arguments": {"order_id": "A123"}}
```

Your code then runs the real Python function, sends the result back to the model,
and the model writes a final answer grounded in that data.

This is the core mechanic behind AI agents.

---

## Prerequisites

- **Python 3.9+** installed (`python --version` to check)
- A **free Groq API key** from https://console.groq.com
- `pip` available

---

## How to run (step by step)

### 1. Get your API key

1. Go to https://console.groq.com and sign up (free).
2. Open **API Keys** → **Create API Key**.
3. Copy the key (it starts with `gsk_...`).

### 2. Open the project folder

```bash
cd order-tool-calling
```

If you're starting from scratch, create the folder and add the files from this repo
into it (`.gitignore`, `main.py`, `requirements.txt`, `.env.example`, `README.md`).

### 3. Create your `.env` file

Copy the template and paste your key:

```bash
cp .env.example .env
```

Then edit `.env` so it looks like:

```
GROQ_API_KEY=gsk_your_actual_key_here
```


### 4. Install dependencies

```bash
pip install -r requirements.txt
```

This installs `groq` and `python-dotenv`.

### 5. Run the script

```bash
python main.py
```

That's it. The script will:

- send three test queries to the model,
- print the **raw API response** for each turn so you can see the `tool_calls` step,
- execute `lookup_order_status` / `lookup_customer` when the model asks,
- print the model's final natural-language answer.

---

## Expected output

You should see something like this for the first query:

```
======================================================================
USER: What's the status of order A123?
======================================================================

=== RAW RESPONSE (turn 1) ===
ChatCompletion(... tool_calls=[ChatCompletionMessageToolCall(... function=Function(name='lookup_order_status', arguments='{"order_id":"A123"}'))])

>>> Model wants to call: lookup_order_status({'order_id': 'A123'})
>>> Tool result: {'order_id': 'A123', 'customer_email': 'alice@example.com', 'status': 'shipped', 'eta': '2026-12-30', 'items': ['Widget', 'Gadget']}

=== RAW RESPONSE (turn 2) ===
ChatCompletion(... content='Order A123 has been shipped and should arrive by 2026-12-30.')

FINAL ANSWER:
Order A123 has been shipped and should arrive by 2026-12-30.
```

For the **unknown** order `Z999`, the tool returns `{"error": "Order not found"}` and the
model should honestly report that it could not find the order.

For the **two-part** query, the model calls `lookup_order_status` and `lookup_customer`
and combines both results into one answer.

---

## Done criteria (what success looks like)

- [x] Asking about a known order ID (`A123`) returns a correct, tool-grounded answer
- [x] Asking about an unknown order ID (`Z999`) returns an honest "not found" answer
- [x] The API key never appears in committed code or Git history
- [x] Printing the raw API response shows a clear tool-call step before the final answer

---

## Project structure

```
order-tool-calling/
├── .env                  ← your API key (NEVER commit)
├── .env.example          ← safe template (committed)
├── .gitignore            ← ignores .env
├── main.py               ← tool functions + schemas + tool-calling loop
├── requirements.txt      ← groq, python-dotenv
└── README.md             ← this file
```

## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=4592)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=4592

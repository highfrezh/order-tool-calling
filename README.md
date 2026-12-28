# Order Triage Agent with Policy Knowledge Base (Week 3)

A customer-support **triage agent** that combines the Week 2 tool-calling loop
with **retrieval-augmented generation (RAG)** over a small policy knowledge base.
The agent reads a ticket, decides which tools to call (including retrieval),
and drafts a reply whose policy claims are traceable to real chunks from
`policies/*.txt`.

## What changed since Week 2

| | Week 2 | Week 3 |
|---|---|---|
| Where rules come from | System prompt + hardcoded Python | `policies/*.txt`, retrieved on demand |
| Tools | 4 | **5** (added `search_policy_docs`) |
| Output schema | category + tools_called + draft_reply | + **policy_sources** (chunk IDs cited) |
| Policy not covered | n/a | Agent says "cannot confirm" instead of inventing a rule |
| Embeddings | none | local `sentence-transformers`, cached in `cache.json` |

## The policy knowledge base

`policies/` contains 5 short `.txt` files:

- `refund_policy.txt` — 30-day window, exceptions for damaged/wrong items, non-refundables
- `shipping_policy.txt` — dispatch times, tracking, late-delivery escalation
- `escalation_policy.txt` — when to escalate to a human
- `account_policy.txt` — login issues, password resets, account deletion
- `payment_policy.txt` — payment methods, duplicate charges, invoices

Each document is split into **chunks of ≤ 150 words** by `chunk_text()`. Every chunk
is embedded once with `sentence-transformers` (`all-MiniLM-L6-v2`) and the vector is
stored in `cache.json`, keyed by a **sha256 hash of the chunk text**. On the next run,
unchanged chunks are loaded from the cache and never re-embedded.

## How retrieval fits into the tool-calling loop

`search_policy_docs(query, top_k=3)` is exposed to the model as a tool, just like
`lookup_order_status` or `check_refund_eligibility`. The system prompt tells the
model to call it **before** drafting any reply that mentions a refund, a deadline,
a shipping timeframe, or any policy rule. The model decides when to call it; it is
not a fixed pre-step.

Retrieval flow:

1. Model asks `search_policy_docs("refund eligibility damaged item")`
2. Your code embeds the query locally (no API call), computes cosine similarity
   against all cached chunk vectors, returns top-3 chunks with source IDs + scores
3. If the top score is **< 0.4**, the tool response includes a `note` warning that
   relevance is low — the model is instructed to say "cannot confirm" instead of
   inventing a rule
4. The model cites the chunks it used in its final JSON's `policy_sources`

## How to run

### 1. Prerequisites

- Python 3.9+
- Free Groq API key from https://console.groq.com
- `pip`

### 2. Setup

```bash
cd order-tool-calling
cp .env.example .env         # paste your key into .env
pip install -r requirements.txt
```

First `pip install` will download torch + the embedding model (~500 MB). After that,
embeddings run locally for free.

### 3. First run (builds cache)

```bash
python main.py
```

You should see:

```
📦 Cache: loaded 0 entries from cache.json
   + embedded refund_policy.txt::chunk_0 (130 words)
   + embedded refund_policy.txt::chunk_1 (95 words)
   ...
📦 Cache: 0 reused, 7 newly embedded, 7 total
```

Then per-ticket output, then a summary.

### 4. Second run (uses cache — this is the "cache is used" criterion)

```bash
python main.py
```

You should see:

```
📦 Cache: loaded 7 entries from cache.json
📦 Cache: 7 reused, 0 newly embedded, 7 total
```

**No chunks re-embedded.** Screenshot this.

### 5. Run a single ticket

```bash
python main.py --ticket T-005
```

### 6. Force rebuild the cache (only if you edited policy files)

```bash
python main.py --rebuild-cache
```

### 7. Verify the safety cap

```bash
python main.py --max-rounds 1 --ticket T-001
```

## Done criteria — how to verify each

| Criterion | Command / check |
|---|---|
| Refund reply cites a real rule from `refund_policy.txt` | Run `python main.py --ticket T-004` → `policy_sources` includes `refund_policy.txt::chunk_0` and the reply quotes the 30-day rule |
| Unknown policy → honest "cannot confirm" | Run `python main.py --ticket T-016` → agent calls `search_policy_docs`, sees low relevance, replies "cannot confirm" (no invented rule) |
| Cache is used (no re-embedding) | Run `python main.py` twice → second run prints `0 newly embedded` |
| ≥ 3 tickets call retrieval before replying | Run full set → summary shows `Tickets that called search_policy_docs: ≥3` |

## Expected output — refund ticket (T-004)

```
TICKET T-004  |  Request a refund
======================================================================
    [round 1] -> classify_ticket_category({'text': '...'})
    [round 1] <- {'category': 'billing'}
    [round 2] -> search_policy_docs({'query': 'refund eligibility delivered items'})
    [round 2] <- refund_policy.txt::chunk_0(0.71), refund_policy.txt::chunk_1(0.42), payment_policy.txt::chunk_0(0.31)
    [round 3] -> check_refund_eligibility({'order_id': 'C789'})
    [round 3] <- {'order_id': 'C789', 'eligible': True, 'reason': 'Delivered 7 days ago — within the 30-day refund window.'}

  📊 RESULT
     category        : billing
     tools called    : classify_ticket_category, search_policy_docs, check_refund_eligibility
     chunks retrieved: refund_policy.txt::chunk_0, refund_policy.txt::chunk_1, payment_policy.txt::chunk_0
     policy sources  : refund_policy.txt::chunk_0
     draft reply     : Hi Carol, your order C789 was delivered 7 days ago and is
                       eligible for a full refund under our Refund Policy (delivered
                       items may be refunded within 30 days of delivery). ...
```

## Expected output — unknown policy ticket (T-016)

```
TICKET T-016  |  Do you offer loyalty discounts?
======================================================================
    [round 1] -> classify_ticket_category({'text': '...'})
    [round 1] <- {'category': 'other'}
    [round 2] -> search_policy_docs({'query': 'loyalty discount long-term customers'})
    [round 2] <- payment_policy.txt::chunk_0(0.24), account_policy.txt::chunk_0(0.22), ... | NOTE: Top match has similarity 0.24 (LOW)...

  📊 RESULT
     category        : other
     tools called    : classify_ticket_category, search_policy_docs, escalate_to_human
     policy sources  : (none)
     draft reply     : I'm sorry, I can't confirm whether we offer a loyalty discount —
                       that policy isn't in our published policy documents. I've
                       escalated this to a human agent who can help.
```

## Project structure

```
order-tool-calling/
├── policies/                    ← 5 policy .txt files
├── cache.json                   ← generated (gitignored), rebuilt on first run
├── tickets.json                 ← 17 tickets (T-001..T-017)
├── main.py                      ← tools + retrieval + agent loop
├── requirements.txt             ← groq, python-dotenv, sentence-transformers
├── .env                         ← your API key (NEVER commit)
├── .env.example                 ← safe template
└── README.md                    ← this file
```


## Internship

This project was built during the remote [AI engineer internship](https://www.skill-me-intern.in/internships/ai-engineer?utm_source=github&utm_medium=readme&utm_campaign=project_readme) at [SkillMe](https://www.skill-me-intern.in/?utm_source=github&utm_medium=readme). Each weekly milestone was reviewed and approved by the SkillMe team.

[![SkillMe AI engineer internship](https://img.shields.io/static/v1?label=SkillMe&message=AI%20engineer%20internship&color=4f46e5)](https://www.skill-me-intern.in/portfolio.html?student_id=4592)

Verified Proof of Work: https://www.skill-me-intern.in/portfolio.html?student_id=4592

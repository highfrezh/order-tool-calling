"""
Week 3 — Support-ticket triage agent with a policy knowledge base (RAG + tool calling).

Builds on Week 2 by adding:
  - policies/*.txt knowledge base
  - chunk_text + local embeddings (sentence-transformers)
  - JSON embedding cache keyed by chunk hash (cache.json)
  - search_policy_docs(query, top_k) tool
  - Updated system prompt + output schema (policy_sources)

Run:
  python main.py                              # all tickets
  python main.py --ticket T-005               # one ticket
  python main.py --max-rounds 1 --ticket T-001  # safety cap check
  python main.py --rebuild-cache              # force re-embed everything
"""

import argparse
import hashlib
import json
import os
import re
from datetime import date

from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL = "qwen/qwen3.8-27b"       
MAX_TOOL_ROUNDS = 6                
TODAY = date(2026, 12, 27)

POLICIES_DIR = "policies"
CACHE_FILE = "cache.json"
MAX_CHUNK_WORDS = 150              
EMBED_MODEL = "all-MiniLM-L6-v2" 

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


# ---------------------------------------------------------------------------
# Embeddings (local, no API key, no rate limit)
# ---------------------------------------------------------------------------

_embedder = None


def get_embedder():
    """Lazy-load the sentence-transformers model (downloads once on first run)."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def embed_text(text: str) -> list:
    """Embed one text into a normalized vector (cosine sim = dot product)."""
    vec = get_embedder().encode(text, normalize_embeddings=True)
    return vec.tolist()


def cosine_similarity(a: list, b: list) -> float:
    """For normalized vectors this is just the dot product."""
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Chunking + cache
# ---------------------------------------------------------------------------

def chunk_text(text: str, max_words: int = MAX_CHUNK_WORDS) -> list:
    """Split a document into paragraph-based chunks of up to max_words words."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    chunks, current, current_words = [], [], 0
    for para in paragraphs:
        para_words = len(para.split())
        if current and current_words + para_words > max_words:
            chunks.append("\n\n".join(current))
            current, current_words = [para], para_words
        else:
            current.append(para)
            current_words += para_words
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    print(f"⚠️  {CACHE_FILE} is empty — rebuilding cache.")
                    return {}
                return json.loads(content)
        except (json.JSONDecodeError, OSError) as e:
            print(f"⚠️  {CACHE_FILE} is unreadable ({e}) — rebuilding cache.")
            return {}
    return {}


def save_cache(cache: dict) -> None:
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


_CACHE = None


def build_or_load_cache(rebuild: bool = False) -> dict:
    """
    Build/load the embedding cache from policies/*.txt.
    Cache key = sha256(chunk text), so unchanged chunks are never re-embedded.
    """
    global _CACHE
    cache = {} if rebuild else load_cache()
    print(f"📦 Cache: {'rebuilding from scratch' if rebuild else f'loaded {len(cache)} entries from {CACHE_FILE}'}")

    reused, newly = 0, 0
    for fname in sorted(os.listdir(POLICIES_DIR)):
        if not fname.endswith(".txt"):
            continue
        with open(os.path.join(POLICIES_DIR, fname), "r", encoding="utf-8") as f:
            text = f.read()

        for i, chunk in enumerate(chunk_text(text)):
            chunk_id = f"{fname}::chunk_{i}"
            h = hashlib.sha256(chunk.encode("utf-8")).hexdigest()

            if h in cache and not rebuild:
                cache[h]["chunk_id"] = chunk_id
                reused += 1
                continue

            vec = embed_text(chunk)
            cache[h] = {"chunk_id": chunk_id, "source": fname, "text": chunk, "vector": vec}
            newly += 1
            print(f"   + embedded {chunk_id} ({len(chunk.split())} words)")

    if newly > 0 or rebuild:
        save_cache(cache)
    print(f"📦 Cache: {reused} reused, {newly} newly embedded, {len(cache)} total")
    _CACHE = cache
    return cache


def get_cache() -> dict:
    global _CACHE
    if _CACHE is None:
        _CACHE = build_or_load_cache()
    return _CACHE


# ---------------------------------------------------------------------------
# Fake order database (unchanged from Week 2)
# ---------------------------------------------------------------------------

ORDERS = {
    "A123": {"customer_email": "alice@example.com", "status": "shipped",    "eta": "2026-12-30", "delivered_date": None,         "items": ["Widget", "Gadget"]},
    "B456": {"customer_email": "bob@example.com",   "status": "processing", "eta": "2027-01-05", "delivered_date": None,         "items": ["Sprocket"]},
    "C789": {"customer_email": "carol@example.com", "status": "delivered",  "eta": None,         "delivered_date": "2026-12-20", "items": ["Gizmo", "Doohickey"]},
    "D012": {"customer_email": "dave@example.com",  "status": "cancelled",  "eta": None,         "delivered_date": None,         "items": ["Thingamajig"]},
    "E345": {"customer_email": "erin@example.com",  "status": "shipped",    "eta": "2026-12-28", "delivered_date": None,         "items": ["Whatsit"]},
    "F678": {"customer_email": "frank@example.com", "status": "delivered",  "eta": None,         "delivered_date": "2026-10-01", "items": ["Gadget Pro"]},
    "G901": {"customer_email": "grace@example.com", "status": "delivered",  "eta": None,         "delivered_date": "2026-12-15", "items": ["Widget Max"]},
    "H234": {"customer_email": "henry@example.com", "status": "processing", "eta": "2027-01-08", "delivered_date": None,         "items": ["Gizmo Lite"]},
}


# ---------------------------------------------------------------------------
# Tools (Week 2 + new search_policy_docs)
# ---------------------------------------------------------------------------

def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping status of an order by its ID."""
    order = ORDERS.get(order_id.upper())
    if not order:
        return {"error": "Order not found", "order_id": order_id.upper()}
    return {"order_id": order_id.upper(), **order}


# def classify_ticket_category(text: str) -> dict:
#     """Classify a support ticket into billing, shipping, bug, or other."""
#     t = text.lower()
#     billing_words = ["refund", "charge", "charged", "invoice", "billing", "payment", "paid", "return"]
#     bug_words = ["bug", "error", "crash", "broken", "not working", "can't log in", "cannot log in", "login", "freeze", "glitch"]
#     shipping_words = ["shipping", "delivery", "delivered", "tracking", "arrived", "where is my order", "order status", "late", "still not here"]

#     if any(w in t for w in billing_words):
#         return {"category": "billing"}
#     if any(w in t for w in bug_words):
#         return {"category": "bug"}
#     if any(w in t for w in shipping_words):
#         return {"category": "shipping"}
#     return {"category": "other"}

def classify_ticket_category(text: str) -> dict:
    t = text.lower()

    # NEW: technical failure + UI context ⇒ bug, even if billing words are present
    tech_failure_words = ["error", "crash", "freeze", "freezes", "broken", "not working", "bug"]
    ui_context_words = ["page", "app", "website", "system", "screen", "checkout"]
    if any(w in t for w in tech_failure_words) and any(c in t for c in ui_context_words):
        return {"category": "bug"}

    billing_words = ["refund", "charge", "charged", "invoice", "billing", "payment", "paid", "return"]
    bug_words = ["bug", "error", "crash", "broken", "not working", "can't log in", "cannot log in", "login", "freeze", "glitch"]
    shipping_words = ["shipping", "delivery", "delivered", "tracking", "arrived", "where is my order", "order status", "late", "still not here"]

    if any(w in t for w in billing_words):
        return {"category": "billing"}
    if any(w in t for w in bug_words):
        return {"category": "bug"}
    if any(w in t for w in shipping_words):
        return {"category": "shipping"}
    return {"category": "other"}

def check_refund_eligibility(order_id: str) -> dict:
    """Rule-based refund eligibility check. NOTE: refund policy has an exception for damaged/wrong items — see policies/refund_policy.txt."""
    order = ORDERS.get(order_id.upper())
    if not order:
        return {"order_id": order_id.upper(), "eligible": False, "reason": "Order not found"}
    status = order["status"]
    if status == "cancelled":
        return {"order_id": order_id.upper(), "eligible": False, "reason": "Order was cancelled; no refund necessary."}
    if status == "processing":
        return {"order_id": order_id.upper(), "eligible": False, "reason": "Order has not shipped yet; refund can only be requested after delivery."}
    if status == "shipped":
        return {"order_id": order_id.upper(), "eligible": False, "reason": "Order is in transit; refund can only be requested after delivery."}
    delivered = date.fromisoformat(order["delivered_date"])
    days = (TODAY - delivered).days
    if days <= 30:
        return {"order_id": order_id.upper(), "eligible": True, "reason": f"Delivered {days} days ago — within the 30-day refund window."}
    return {"order_id": order_id.upper(), "eligible": False, "reason": f"Delivered {days} days ago — outside the 30-day refund window."}


def escalate_to_human(reason: str) -> dict:
    """Escalate to a human agent."""
    return {"escalated": True, "reason": reason, "queue": "tier2-support"}


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Search the company policy knowledge base for the most relevant chunks."""
    cache = get_cache()
    q_vec = embed_text(query)

    scored = [(cosine_similarity(q_vec, entry["vector"]), entry) for entry in cache.values()]
    scored.sort(key=lambda x: x[0], reverse=True)

    results = [
        {"source": entry["chunk_id"], "text": entry["text"], "score": round(score, 4)}
        for score, entry in scored[:top_k]
    ]

    response = {"results": results}
    if not results:
        response["note"] = "No policy chunks available. Say you cannot confirm."
    elif results[0]["score"] < 0.4:
        response["note"] = (
            f"Top match has similarity {results[0]['score']:.2f} (LOW). "
            "This likely means the requested policy is not covered. "
            "Do NOT invent a rule — say you cannot confirm and consider escalating."
        )
    return response


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current shipping status, ETA, and items of an order by its ID. Use this whenever the ticket mentions an order and asks about shipping or delivery.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "The order ID, e.g. A123"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_ticket_category",
            "description": "Classify a support ticket into one of: billing, shipping, bug, other. Call this first on the ticket subject + body.",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string", "description": "The ticket subject and body combined."}},
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_eligibility",
            "description": "Check whether an order is eligible for a refund. Call this BEFORE replying to any ticket that mentions a refund, return, or duplicate charge. Requires an order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string", "description": "The order ID, e.g. C789"}},
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_human",
            "description": "Escalate a ticket to a human agent when the ticket is too confusing, abusive, or the automated agent cannot decide what to do.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "Short reason for escalation."}},
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy_docs",
            "description": (
                "Search the company policy knowledge base for rules about refunds, shipping, "
                "escalation, accounts, and payments. Call this BEFORE drafting any reply that "
                "mentions a refund, a deadline, a shipping timeframe, or any policy rule. "
                "Base your reply on the retrieved text and cite the source chunk in policy_sources. "
                "If the tool returns low-relevance results or nothing relevant, say you cannot "
                "confirm the policy — do NOT invent a rule."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Short query describing the policy rule you need, e.g. 'refund eligibility window for delivered items'"},
                    "top_k": {"type": "integer", "description": "Number of chunks to retrieve (default 3)", "default": 3},
                },
                "required": ["query"],
            },
        },
    },
]

AVAILABLE_FUNCTIONS = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a customer-support triage agent with access to a company policy knowledge base.

For every ticket you receive:

STEP 1 — ALWAYS call classify_ticket_category on the ticket subject + body first.

STEP 2 — Gather context:
  • If the ticket mentions a refund, return, duplicate charge, deadline, shipping timeframe,
    invoice, or ANY policy rule, call search_policy_docs with a short query describing the
    rule you need. Base any policy claim in your reply on the retrieved text, and cite the
    source chunk ID (e.g. "refund_policy.txt::chunk_0") in policy_sources.
  • If the ticket mentions an order ID AND asks about shipping/delivery/status, call
    lookup_order_status(order_id).
  • If the ticket mentions a refund, return, or a duplicate charge AND an order ID is
    provided, call check_refund_eligibility(order_id) BEFORE you draft a reply.
  • If the ticket is too confusing, abusive, or you cannot decide what to do, call
    escalate_to_human(reason).
  • Do NOT call search_policy_docs for routine bug tickets (crash/freeze/error reports)
    unless the ticket also mentions a refund, a deadline, a policy rule, or an invoice.
    For pure bug reports, just call classify_ticket_category and draft the acknowledgement.

STEP 3 — Once you have the context you need, STOP calling tools and reply with a PLAIN TEXT
message containing ONLY a JSON object (do NOT call a tool named "JSON" or any other tool
for this):

  {
    "category": "billing" | "shipping" | "bug" | "other",
    "category_confidence": 0.0 to 1.0,
    "tools_called": ["tool_name", ...],
    "draft_reply": "short, polite reply to the customer",
    "policy_sources": ["source_chunk_id", ...]
  }

For category_confidence: use a number between 0 and 1.
  - Use >= 0.8 when the ticket clearly fits one category.
  - Use <= 0.6 when the ticket is ambiguous, confusing, or could fit multiple categories.
  - Do NOT report high confidence if you are unsure.

Rules:
- Never guess an order status or refund eligibility — always call the tool.
- Never invent a policy rule. If search_policy_docs returns low-relevance results or nothing
  relevant, say you cannot confirm the policy and consider escalating — BUT:
    * For tickets classified as "bug" where the ticket describes a routine technical failure
      (crash, freeze, error message) and does NOT ask about a refund, discount, or a
      specific policy rule, do NOT escalate. Acknowledge the bug and state that it will
      be investigated. Escalation is only for: refunds on orders >60 days old, policy
      questions not covered by the docs, abusive/confusing tickets, or legal/chargeback
      threats.
- Never call the same tool twice with the same arguments.
- If a tool returns an error (e.g. order not found), report that honestly in the reply.
- Every policy claim in draft_reply must be traceable to a chunk listed in policy_sources.
- After you have called all needed tools, do NOT call more tools — just return the JSON.
"""


# ---------------------------------------------------------------------------
# Error recovery (Groq JSON-tool quirk from Week 2)
# ---------------------------------------------------------------------------

def extract_json_from_error(err):
    """Groq returns 400 tool_use_failed when the model tries to return its final answer as a fake tool call."""
    try:
        body = err.body if hasattr(err, "body") and err.body else None
        if body is None:
            body = err.response.json()
        err_info = body.get("error", {}) if isinstance(body, dict) else {}
        failed = err_info.get("failed_generation")
        if not failed:
            return None
        parsed = json.loads(failed)
        arguments = parsed.get("arguments")
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            return json.loads(arguments)
    except Exception:
        return None
    return None


def parse_agent_output(content: str) -> dict:
    """Extract the JSON answer from the model's final message, tolerating fences/prose."""
    if not content:
        return {"category": "other", "draft_reply": "No reply generated.",
                "tools_called": [], "policy_sources": [], "category_confidence": None}

    text = content.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            try:
                data = json.loads(m.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, dict):
        data = {"category": "other", "draft_reply": text[:300] if text else "No reply generated."}

    data.setdefault("category", "other")
    data.setdefault("draft_reply", "No reply generated.")
    data.setdefault("tools_called", [])
    if isinstance(data.get("policy_sources"), str):
        data["policy_sources"] = [data["policy_sources"]]
    data.setdefault("policy_sources", [])

    # category_confidence: keep None if missing so guardrail only fires on explicit low
    if "category_confidence" in data:
        try:
            data["category_confidence"] = float(data["category_confidence"])
        except (TypeError, ValueError):
            data["category_confidence"] = None
    else:
        data["category_confidence"] = None

    return data


# ---------------------------------------------------------------------------
# Guardrail — force escalation when the agent is unsure or ungrounded
# ---------------------------------------------------------------------------

GUARDRAIL_CONFIDENCE_THRESHOLD = 0.7
POLICY_KEYWORDS = ["refund", "policy", "deadline", "warranty", "shipping",
                   "delivery", "return", "charge", "invoice", "payment"]


def apply_guardrail(ticket: dict, result: dict) -> tuple:
    """
    Force escalation when the agent is unsure or ungrounded.
    Returns (was_escalated: bool, reason: str | None). Mutates result in place.
    """
    text = ((ticket.get("subject") or "") + " " + (ticket.get("body") or "")).lower()
    mentions_policy = any(w in text for w in POLICY_KEYWORDS)
    tools_called = result.get("tools_called", [])

    # Condition A: policy-related ticket but agent called zero tools
    if mentions_policy and len(tools_called) == 0:
        reason = "policy ticket but agent called no tools"
        _force_escalate(result, reason)
        return True, reason

    # Condition B: agent reported low category confidence
    conf = result.get("category_confidence")
    if conf is not None and conf < GUARDRAIL_CONFIDENCE_THRESHOLD:
        reason = f"low category confidence ({conf:.2f})"
        _force_escalate(result, reason)
        return True, reason

    # Condition C: retrieval returned only low-relevance chunks but agent didn't escalate
    if result.get("low_similarity_search") and "escalate_to_human" not in tools_called:
        reason = "low-relevance retrieval without escalation"
        _force_escalate(result, reason)
        return True, reason

    return False, None


def _force_escalate(result: dict, reason: str) -> None:
    """Mutate result to force an escalate_to_human outcome."""
    result["category"] = "other"
    result["draft_reply"] = (
        "We want to make sure you receive an accurate answer, so we've escalated "
        "this ticket to a human agent who will follow up shortly."
    )
    tools = list(result.get("tools_called", []))
    if "escalate_to_human" not in tools:
        tools.append("escalate_to_human")
    result["tools_called"] = tools
    result["policy_sources"] = []
    result["guardrail_reason"] = reason


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------

def _summary(fn_name: str, result: dict) -> str:
    if fn_name == "search_policy_docs":
        parts = [f"{r['source']}({r['score']})" for r in result.get("results", [])]
        s = ", ".join(parts) if parts else "(no results)"
        if result.get("note"):
            s += f" | NOTE: {result['note']}"
        return s
    return json.dumps(result)[:400]


def run_ticket_agent(ticket: dict, max_rounds: int = MAX_TOOL_ROUNDS) -> dict:
    """Run the triage agent on one ticket and return its structured answer."""
    user_message = (
        f"Ticket ID: {ticket['id']}\n"
        f"Subject: {ticket['subject']}\n"
        f"Customer email: {ticket.get('customer_email') or 'n/a'}\n"
        f"Order ID: {ticket.get('order_id') or 'none'}\n"
        f"Body:\n{ticket['body']}"
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    tools_called_raw, chunks_retrieved = [], []
    low_sim_seen = False
    rounds_used = 0
    final_content = None
    hit_cap = False

    while rounds_used < max_rounds:
        rounds_used += 1

        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto",
            )
        except Exception as err:
            recovered = extract_json_from_error(err)
            if recovered is not None:
                print(f"    [round {rounds_used}] recovered final answer from tool_use_failed error")
                final_content = json.dumps(recovered)
                break
            raise

        message = response.choices[0].message
        if not message.tool_calls:
            final_content = message.content
            break

        messages.append(message)

        for tc in message.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            tools_called_raw.append(fn_name)
            print(f"    [round {rounds_used}] -> {fn_name}({fn_args})")

            result = AVAILABLE_FUNCTIONS[fn_name](**fn_args)

            if fn_name == "search_policy_docs":
                for r in result.get("results", []):
                    chunks_retrieved.append(r["source"])
                if "note" in result and "LOW" in result["note"]:
                    low_sim_seen = True

            print(f"    [round {rounds_used}] <- {_summary(fn_name, result)}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "name": fn_name,
                "content": json.dumps(result),
            })

    if final_content is None:
        hit_cap = True
        print(f"    ⚠️  Safety cap ({max_rounds} rounds) reached — stopping.")
        final_content = json.dumps({
            "category": "other", "category_confidence": 0.0,
            "tools_called": [], "policy_sources": [],
            "draft_reply": "We could not process this ticket automatically. A human agent will follow up.",
        })

    parsed = parse_agent_output(final_content)
    parsed["tools_called"] = list(dict.fromkeys(tools_called_raw))
    parsed["chunks_retrieved"] = list(dict.fromkeys(chunks_retrieved))
    parsed["low_similarity_search"] = low_sim_seen
    parsed["rounds_used"] = rounds_used
    parsed["hit_cap"] = hit_cap

    # Guardrail: force escalation when the agent is unsure or ungrounded
    escalated, reason = apply_guardrail(ticket, parsed)
    parsed["escalated_by_guardrail"] = bool(escalated)
    parsed["guardrail_reason"] = reason

    return parsed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run the support-triage agent over tickets.json")
    parser.add_argument("--max-rounds", type=int, default=MAX_TOOL_ROUNDS,
                        help=f"Safety cap on tool-call rounds (default {MAX_TOOL_ROUNDS})")
    parser.add_argument("--ticket", help="Run only the ticket with this ID (e.g. T-005)")
    parser.add_argument("--rebuild-cache", action="store_true",
                        help="Force rebuild of the embedding cache from policies/*.txt")
    args = parser.parse_args()

    # Build/load the embedding cache BEFORE running so the cache message is visible.
    build_or_load_cache(rebuild=args.rebuild_cache)

    with open("tickets.json", "r", encoding="utf-8") as f:
        tickets = json.load(f)

    if args.ticket:
        tickets = [t for t in tickets if t["id"] == args.ticket]
        if not tickets:
            print(f"No ticket with id {args.ticket}")
            return

    summary = []
    for ticket in tickets:
        print("\n" + "=" * 72)
        print(f"TICKET {ticket['id']}  |  {ticket['subject']}")
        print("=" * 72)

        result = run_ticket_agent(ticket, max_rounds=args.max_rounds)

        print("\n  📊 RESULT")
        print(f"     category        : {result['category']}")
        print(f"     tools called    : {', '.join(result['tools_called']) or '(none)'}")
        print(f"     chunks retrieved: {', '.join(result['chunks_retrieved']) or '(none)'}")
        print(f"     policy sources  : {', '.join(result['policy_sources']) or '(none)'}")
        print(f"     rounds used     : {result['rounds_used']}")
        print(f"     hit cap         : {result['hit_cap']}")
        print(f"     draft reply     : {result['draft_reply']}")

        if result.get("escalated_by_guardrail"):
            print(f"     ⚠️  escalated by guardrail: {result.get('guardrail_reason')}")

        summary.append({
            "id": ticket["id"], "category": result["category"],
            "tools_called": result["tools_called"],
            "policy_sources": result["policy_sources"],
            "hit_cap": result["hit_cap"],
        })

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for s in summary:
        print(f"  {s['id']:6}  {s['category']:9}  tools={s['tools_called']}  policy={s['policy_sources']}  cap={s['hit_cap']}")

    retrieval = [s for s in summary if "search_policy_docs" in s["tools_called"]]
    cited = [s for s in summary if s["policy_sources"]]
    caps = [s for s in summary if s["hit_cap"]]
    print(f"\n✅ Tickets that called search_policy_docs: {len(retrieval)}")
    print(f"✅ Tickets that cited policy sources:      {len(cited)}")
    print(f"✅ Tickets that hit the safety cap:        {len(caps)}")


if __name__ == "__main__":
    main()
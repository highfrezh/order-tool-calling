"""
Week 2 — Support-ticket triage agent with multi-round tool calling.

The agent receives a support ticket, decides which combination of tools to call
across multiple rounds, and produces a final structured answer:
category + tools_called + draft_reply.

Tools:
    - lookup_order_status(order_id)
    - classify_ticket_category(text)
    - check_refund_eligibility(order_id)
    - escalate_to_human(reason)      [stretch]

Run:
    python main.py                              # all tickets
    python main.py --ticket T-001               # one ticket
    python main.py --max-rounds 1 --ticket T-001  # verify safety cap
"""

import argparse
import json
import os
import re
from datetime import date

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "openai/gpt-oss-120b"       # or "llama-3.3-70b-versatile"
MAX_TOOL_ROUNDS = 5
TODAY = date(2026, 12, 27)          # fixed "today" for deterministic refund math

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


# ---------------------------------------------------------------------------
# Fake database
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
# Tools (the actual Python functions the model can call)
# ---------------------------------------------------------------------------

def lookup_order_status(order_id: str) -> dict:
    """Look up the current shipping status of an order by its ID."""
    order = ORDERS.get(order_id.upper())
    if not order:
        return {"error": "Order not found", "order_id": order_id.upper()}
    return {"order_id": order_id.upper(), **order}


def classify_ticket_category(text: str) -> dict:
    """Classify a support ticket into billing, shipping, bug, or other using keywords."""
    t = text.lower()

    billing_words = ["refund", "charge", "charged", "invoice", "billing", "payment", "paid", "return"]
    bug_words = ["bug", "error", "crash", "broken", "not working", "can't log in", "cannot log in", "login", "freeze", "glitch"]
    shipping_words = ["shipping", "delivery", "delivered", "tracking", "arrived", "where is my order", "order status", "late", "still not here"]

    # Billing checked first so "refund for order X" maps to billing, not shipping.
    if any(w in t for w in billing_words):
        return {"category": "billing"}
    if any(w in t for w in bug_words):
        return {"category": "bug"}
    if any(w in t for w in shipping_words):
        return {"category": "shipping"}
    return {"category": "other"}

# def classify_ticket_category(text: str) -> dict:
#     t = text.lower()

#     billing_words = ["refund", "charge", "charged", "invoice", "billing", "payment", "paid", "return"]
#     bug_words = ["bug", "error", "crash", "broken", "not working", "can't log in", "cannot log in", "login", "freeze", "glitch"]
#     shipping_words = ["shipping", "delivery", "delivered", "tracking", "arrived", "where is my order", "order status", "late", "still not here"]

#     # BUGGY VERSION — shipping checked first
#     if any(w in t for w in shipping_words):
#         return {"category": "shipping"}
#     if any(w in t for w in billing_words):
#         return {"category": "billing"}
#     if any(w in t for w in bug_words):
#         return {"category": "bug"}
#     return {"category": "other"}


def check_refund_eligibility(order_id: str) -> dict:
    """Check whether an order is eligible for a refund (simple rule-based)."""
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
    """Escalate a ticket to a human agent when automated triage cannot handle it."""
    return {"escalated": True, "reason": reason, "queue": "tier2-support"}


# ---------------------------------------------------------------------------
# Tool schemas (what the model sees)
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current shipping status, ETA, and items of an order by its ID. Use this whenever the ticket mentions an order and asks about shipping or delivery.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, e.g. A123"},
                },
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
                "properties": {
                    "text": {"type": "string", "description": "The ticket subject and body combined."},
                },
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
                "properties": {
                    "order_id": {"type": "string", "description": "The order ID, e.g. C789"},
                },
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
                "properties": {
                    "reason": {"type": "string", "description": "Short reason for escalation."},
                },
                "required": ["reason"],
            },
        },
    },
]

AVAILABLE_FUNCTIONS = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
}


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a customer-support triage agent. For every ticket you receive:

STEP 1 — ALWAYS call classify_ticket_category on the ticket subject + body first.

STEP 2 — Based on what the ticket says:
  • If the ticket mentions an order ID AND asks about shipping/delivery/status, call lookup_order_status(order_id).
  • If the ticket mentions a refund, return, or a duplicate charge AND an order ID is provided, call check_refund_eligibility(order_id) BEFORE you draft a reply.
  • If the ticket is too confusing, abusive, or you cannot decide what to do, call escalate_to_human(reason).

STEP 3 — Once you have the context you need, return a FINAL JSON object (and NO tool calls):
  {
    "category": "billing" | "shipping" | "bug" | "other",
    "tools_called": ["tool_name", ...],
    "draft_reply": "short, polite reply to the customer"
  }

Rules:
- Never guess an order status or refund eligibility — always call the tool.
- Never call the same tool twice with the same arguments.
- If a tool returns an error (e.g. order not found), report that honestly in the reply.
- After you have called all needed tools, do NOT call more tools — just return the JSON.
"""


# ---------------------------------------------------------------------------
# Agent loop (multi-round tool calling with safety cap)
# ---------------------------------------------------------------------------

def parse_agent_output(content: str) -> dict:
    """Extract the JSON answer from the model's final message, tolerating fences/prose."""
    if not content:
        return {"category": "other", "draft_reply": "No reply generated.", "tools_called": []}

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
    return data

def extract_json_from_error(err) -> dict | None:
    """
    Groq returns 400 tool_use_failed when the model tries to return its
    final answer as a fake tool call (e.g. a tool named "JSON").
    The error body contains `failed_generation` with the JSON we wanted.
    """
    try:
        body = err.body if hasattr(err, "body") and err.body else None
        if body is None:
            # Some SDK versions expose it as err.response.json()
            body = err.response.json()
        err_info = body.get("error", {}) if isinstance(body, dict) else {}
        failed = err_info.get("failed_generation")
        if not failed:
            return None
        # failed_generation looks like:
        # {"name": "JSON", "arguments": {"category": "...", ...}}
        parsed = json.loads(failed)
        arguments = parsed.get("arguments")
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            return json.loads(arguments)
    except Exception:
        return None
    return None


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

    tools_called_raw = []
    rounds_used = 0
    final_content = None
    hit_cap = False

    while rounds_used < max_rounds:
        rounds_used += 1

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except Exception as err:
            # Groq quirk: model tries to return its final JSON answer as a
            # fake tool call → 400 tool_use_failed. Recover from it.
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

        # Append the assistant message containing the tool calls.
        messages.append(message)

        for tc in message.tool_calls:
            fn_name = tc.function.name
            fn_args = json.loads(tc.function.arguments)
            tools_called_raw.append(fn_name)

            print(f"    [round {rounds_used}] -> {fn_name}({fn_args})")

            result = AVAILABLE_FUNCTIONS[fn_name](**fn_args)

            print(f"    [round {rounds_used}] <- {result}")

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
            "category": "other",
            "tools_called": [],
            "draft_reply": "We could not process this ticket automatically. A human agent will follow up.",
        })

    parsed = parse_agent_output(final_content)
    parsed["tools_called"] = list(dict.fromkeys(tools_called_raw))  # unique, order-preserving
    parsed["tools_called_raw_count"] = len(tools_called_raw)
    parsed["rounds_used"] = rounds_used
    parsed["hit_cap"] = hit_cap
    return parsed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Run the support-triage agent over tickets.json")
    parser.add_argument("--max-rounds", type=int, default=MAX_TOOL_ROUNDS,
                        help=f"Safety cap on tool-call rounds (default {MAX_TOOL_ROUNDS})")
    parser.add_argument("--ticket", help="Run only the ticket with this ID (e.g. T-001)")
    args = parser.parse_args()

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
        print(f"     category      : {result['category']}")
        print(f"     tools called  : {', '.join(result['tools_called']) or '(none)'}")
        print(f"     rounds used   : {result['rounds_used']}")
        print(f"     hit cap       : {result['hit_cap']}")
        print(f"     draft reply   : {result['draft_reply']}")

        summary.append({
            "id": ticket["id"],
            "category": result["category"],
            "tools_called": result["tools_called"],
            "hit_cap": result["hit_cap"],
        })

    print("\n" + "=" * 72)
    print("SUMMARY")
    print("=" * 72)
    for s in summary:
        print(f"  {s['id']:6}  {s['category']:9}  tools={s['tools_called']}  cap={s['hit_cap']}")

    multi = [s for s in summary if len(s["tools_called"]) >= 2]
    caps = [s for s in summary if s["hit_cap"]]
    print(f"\n✅ Tickets that called 2+ different tools: {len(multi)}")
    print(f"✅ Tickets that hit the safety cap:        {len(caps)}")


if __name__ == "__main__":
    main()
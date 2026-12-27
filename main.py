"""
Order support assistant with tool calling.

Flow:
  1. User asks a question.
  2. Model responds with a tool call (name + arguments).
  3. We execute the matching Python function.
  4. We send the tool result back to the model.
  5. Model produces a grounded natural-language answer.
"""

import json
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

MODEL = "openai/gpt-oss-120b"  
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


# ---------------------------------------------------------------------------
# 1. Fake database
# ---------------------------------------------------------------------------

ORDERS = {
    "A123": {
        "customer_email": "alice@example.com",
        "status": "shipped",
        "eta": "2026-12-30",
        "items": ["Widget", "Gadget"],
    },
    "B456": {
        "customer_email": "bob@example.com",
        "status": "processing",
        "eta": "2027-01-05",
        "items": ["Sprocket"],
    },
    "C789": {
        "customer_email": "carol@example.com",
        "status": "delivered",
        "eta": "2026-12-20",
        "items": ["Gizmo", "Doohickey"],
    },
    "D012": {
        "customer_email": "dave@example.com",
        "status": "cancelled",
        "eta": None,
        "items": ["Thingamajig"],
    },
    "E345": {
        "customer_email": "erin@example.com",
        "status": "shipped",
        "eta": "2026-12-28",
        "items": ["Whatsit"],
    },
}

CUSTOMERS = {
    "alice@example.com": {"name": "Alice", "tier": "gold"},
    "bob@example.com": {"name": "Bob", "tier": "silver"},
    "carol@example.com": {"name": "Carol", "tier": "gold"},
    "dave@example.com": {"name": "Dave", "tier": "bronze"},
    "erin@example.com": {"name": "Erin", "tier": "silver"},
}


# ---------------------------------------------------------------------------
# 2. The actual Python functions the model is allowed to call
# ---------------------------------------------------------------------------

def lookup_order_status(order_id: str) -> dict:
    """
    Look up the current shipping status of an order by its ID.
    Returns the order dict, or an error dict if the order does not exist.
    """
    order = ORDERS.get(order_id.upper())
    if not order:
        return {"error": "Order not found"}
    return {"order_id": order_id.upper(), **order}


def lookup_customer(email: str) -> dict:
    """
    Look up a customer's name and loyalty tier by email address.
    Returns the customer dict, or an error dict if not found.
    """
    customer = CUSTOMERS.get(email.lower())
    if not customer:
        return {"error": "Customer not found"}
    return {"email": email.lower(), **customer}


# ---------------------------------------------------------------------------
# 3. Tool schemas — this is what the MODEL sees.
#    The model never sees the Python code above.
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Look up the current shipping status of an order by its ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, e.g. A123",
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_customer",
            "description": "Look up a customer's name and loyalty tier by email address.",
            "parameters": {
                "type": "object",
                "properties": {
                    "email": {
                        "type": "string",
                        "description": "The customer email address",
                    }
                },
                "required": ["email"],
            },
        },
    },
]

AVAILABLE_FUNCTIONS = {
    "lookup_order_status": lookup_order_status,
    "lookup_customer": lookup_customer,
}


# ---------------------------------------------------------------------------
# 4. The tool-calling loop
# ---------------------------------------------------------------------------

def run_conversation(user_prompt: str, max_tool_turns: int = 5) -> str:
    """
    Run one user query through the model, executing any tool calls
    the model requests, until the model produces a final text answer.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful order-support assistant. "
                "Always use the provided tools to look up order statuses and customer details. "
                "Never guess or invent an order status. "
                "If a tool returns an error, tell the user honestly that the record was not found."
            ),
        },
        {"role": "user", "content": user_prompt},
    ]

    for turn in range(max_tool_turns):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )

        # ---- Show the raw response so you can SEE the tool-call step ----
        print(f"\n=== RAW RESPONSE (turn {turn + 1}) ===")
        print(response)

        message = response.choices[0].message
        tool_calls = message.tool_calls

        # ---- No tool call → the model answered directly ----
        if not tool_calls:
            return message.content

        # ---- The model wants to call one or more tools ----
        messages.append(message)

        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_to_call = AVAILABLE_FUNCTIONS[function_name]
            function_args = json.loads(tool_call.function.arguments)

            print(f"\n>>> Model wants to call: {function_name}({function_args})")

            function_response = function_to_call(**function_args)
            print(f">>> Tool result: {function_response}")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": function_name,
                    "content": json.dumps(function_response),
                }
            )

        # Loop back: send the tool results to the model for its next turn.

    return "Reached maximum tool-call turns without a final answer."


# ---------------------------------------------------------------------------
# 5. Test it
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    queries = [
        "What's the status of order A123?",           # known order
        "What's the status of order Z999?",           # unknown order
        "What's the status of order A123, and who is the customer with email alice@example.com?",  # two-part / chaining
    ]

    for query in queries:
        print("\n" + "=" * 70)
        print(f"USER: {query}")
        print("=" * 70)
        answer = run_conversation(query)
        print(f"\nFINAL ANSWER:\n{answer}")
"""
FastAPI wrapper for the triage agent.

Endpoints:
  POST /triage   — run the agent on one ticket
  GET  /health   — health check
  GET  /         — index

Run:
  uvicorn api:app --reload --port 8000
Then visit http://localhost:8000/docs
"""

import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from main import run_ticket_agent, build_or_load_cache

LOG_FILE = "triage.log"


def log_request(ticket_id: str, category: str, tools: list, elapsed_ms: int, status: str) -> None:
    tools_str = ",".join(tools) if tools else "-"
    line = (
        f"{datetime.now().isoformat(timespec='seconds')} | "
        f"{ticket_id} | {category} | {tools_str} | {elapsed_ms}ms | {status}\n"
    )
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line)


@asynccontextmanager
async def lifespan(app: FastAPI):
    build_or_load_cache()  # warm the cache at startup
    yield


app = FastAPI(title="Order Triage Agent API", version="1.0.0", lifespan=lifespan)


class TicketIn(BaseModel):
    id: Optional[str] = "T-000"
    subject: str = Field(..., min_length=1, max_length=200)
    body: str = Field(..., min_length=1, max_length=5000)
    customer_email: Optional[str] = None
    order_id: Optional[str] = None


class TriageOut(BaseModel):
    ticket_id: str
    category: str
    category_confidence: Optional[float] = None
    draft_reply: str
    tools_called: list
    policy_sources: list
    escalated_by_guardrail: bool
    guardrail_reason: Optional[str] = None
    elapsed_ms: int


@app.post("/triage", response_model=TriageOut)
def triage(ticket: TicketIn):
    start = time.time()
    ticket_dict = ticket.model_dump()

    try:
        result = run_ticket_agent(ticket_dict)
    except Exception as e:
        elapsed_ms = int((time.time() - start) * 1000)
        log_request(ticket.id, "ERROR", [], elapsed_ms, f"AGENT_EXCEPTION:{type(e).__name__}")
        err_type = type(e).__name__
        if "RateLimit" in err_type:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again later.")
        if "Timeout" in err_type or "timed out" in str(e).lower():
            raise HTTPException(status_code=504, detail="Agent request timed out.")
        raise HTTPException(status_code=500, detail="Agent failed to process ticket.")

    elapsed_ms = int((time.time() - start) * 1000)
    status = "GUARDRAIL_ESCALATED" if result.get("escalated_by_guardrail") else "OK"
    log_request(ticket.id, result["category"], result["tools_called"], elapsed_ms, status)

    return TriageOut(
        ticket_id=ticket.id,
        category=result["category"],
        category_confidence=result.get("category_confidence"),
        draft_reply=result["draft_reply"],
        tools_called=result["tools_called"],
        policy_sources=result.get("policy_sources", []),
        escalated_by_guardrail=result.get("escalated_by_guardrail", False),
        guardrail_reason=result.get("guardrail_reason"),
        elapsed_ms=elapsed_ms,
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def root():
    return {
        "name": "Order Triage Agent API",
        "docs": "/docs",
        "endpoints": ["POST /triage", "GET /health"],
    }
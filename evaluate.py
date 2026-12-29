"""
Evaluation script for the triage agent.

Loads eval_tickets.json, runs each ticket through the SAME agent function
the API uses (run_ticket_agent from main.py), and checks expectations:
  - category match
  - policy citation match (expected_policy_topic appears in policy_sources)
  - required tools were called
  - escalation outcome matches expected_should_escalate

Prints per-ticket PASS/FAIL plus an overall accuracy percentage.

Run:
    python evaluate.py
    python evaluate.py --verbose
"""

import argparse
import json
import sys

from main import run_ticket_agent, build_or_load_cache

EVAL_FILE = "eval_tickets.json"


def check_ticket(ticket: dict, result: dict) -> list:
    """Return a list of (name, passed, message) checks for this ticket."""
    checks = []

    exp_cat = ticket.get("expected_category")
    if exp_cat is not None:
        checks.append((
            "category",
            result["category"] == exp_cat,
            f"expected {exp_cat}, got {result['category']}",
        ))

    exp_topic = ticket.get("expected_policy_topic")
    if exp_topic is not None:
        sources = result.get("policy_sources", [])
        cited = any(s.startswith(exp_topic) for s in sources)
        checks.append((
            "policy",
            cited,
            f"expected source starting with '{exp_topic}', got {sources}",
        ))

    exp_tools = ticket.get("expected_tools")
    if exp_tools:
        called = set(result.get("tools_called", []))
        missing = [t for t in exp_tools if t not in called]
        checks.append((
            "tools",
            len(missing) == 0,
            f"missing {missing}" if missing else "all expected tools called",
        ))

    exp_esc = ticket.get("expected_should_escalate")
    if exp_esc is not None:
        escalated = (
            result.get("escalated_by_guardrail", False)
            or "escalate_to_human" in result.get("tools_called", [])
        )
        checks.append((
            "escalation",
            escalated == exp_esc,
            f"expected escalate={exp_esc}, got {escalated}",
        ))

    return checks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", action="store_true",
                        help="Print full failure detail per ticket")
    args = parser.parse_args()

    build_or_load_cache()

    with open(EVAL_FILE, "r", encoding="utf-8") as f:
        eval_tickets = json.load(f)

    print(f"\nEvaluating {len(eval_tickets)} tickets from {EVAL_FILE}...\n")
    header = f"{'ID':8} {'CAT':10} {'CHECKS':30} {'RESULT':8} {'TIME':8}"
    print(header)
    print("-" * 80)

    passed, total = 0, 0
    cat_ok, cat_n = 0, 0
    pol_ok, pol_n = 0, 0
    tools_ok, tools_n = 0, 0
    esc_ok, esc_n = 0, 0
    failures = []

    import time as _time

    for ticket in eval_tickets:
        t0 = _time.time()
        try:
            result = run_ticket_agent(ticket)
        except Exception as e:
            elapsed = int((_time.time() - t0) * 1000)
            print(f"{ticket['id']:8} {'ERROR':10} {'-':30} {'ERROR':8} {elapsed:8}ms  {e}")
            failures.append((ticket, None, [("agent_error", False, str(e))]))
            total += 1
            continue
        elapsed = int((_time.time() - t0) * 1000)

        checks = check_ticket(ticket, result)
        all_pass = all(c[1] for c in checks) if checks else True
        passed += int(all_pass)
        total += 1

        if ticket.get("expected_category") is not None:
            cat_n += 1
            cat_ok += int(next(c[1] for c in checks if c[0] == "category"))
        if ticket.get("expected_policy_topic") is not None:
            pol_n += 1
            pol_ok += int(next(c[1] for c in checks if c[0] == "policy"))
        if ticket.get("expected_tools"):
            tools_n += 1
            tools_ok += int(next(c[1] for c in checks if c[0] == "tools"))
        if ticket.get("expected_should_escalate") is not None:
            esc_n += 1
            esc_ok += int(next(c[1] for c in checks if c[0] == "escalation"))

        check_str = " ".join(("✓" if c[1] else "✗") + c[0][0].upper() for c in checks)
        status = "PASS" if all_pass else "FAIL"
        print(f"{ticket['id']:8} {result['category']:10} {check_str:30} {status:8} {elapsed:8}ms")

        if not all_pass:
            failures.append((ticket, result, checks))

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  Overall:                  {passed}/{total} passed  ({100*passed/total:.1f}%)")
    if cat_n:
        print(f"  Category accuracy:        {cat_ok}/{cat_n}  ({100*cat_ok/cat_n:.1f}%)")
    if pol_n:
        print(f"  Policy citation accuracy: {pol_ok}/{pol_n}  ({100*pol_ok/pol_n:.1f}%)")
    if tools_n:
        print(f"  Tool correctness:         {tools_ok}/{tools_n}  ({100*tools_ok/tools_n:.1f}%)")
    if esc_n:
        print(f"  Escalation correctness:   {esc_ok}/{esc_n}  ({100*esc_ok/esc_n:.1f}%)")

    if failures:
        print(f"\n  {len(failures)} failing ticket(s):")
        for ticket, result, checks in failures:
            print(f"\n  - {ticket['id']}: {ticket['subject']}")
            for name, ok, msg in checks:
                if not ok:
                    print(f"      ✗ {name}: {msg}")
            if args.verbose and result:
                print(f"      category: {result['category']}")
                print(f"      tools: {result['tools_called']}")
                print(f"      policy_sources: {result.get('policy_sources')}")
                print(f"      escalated_by_guardrail: {result.get('escalated_by_guardrail')}")
                print(f"      draft: {result['draft_reply'][:250]}")

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
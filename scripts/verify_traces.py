"""Replay submission traces against the catalog without making any API requests."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from travel_agent.models import PlanResult
from travel_agent.tools import TOOL_MODELS, TravelTools
from travel_agent.validation import parse_request, validate_final


def verify(path: Path, require_recovery: bool = False) -> dict:
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not events or events[0]["event"] != "run_start" or events[0]["mode"] != "live_api":
        raise ValueError("Expected a CLI live_api run_start")
    if [event["sequence"] for event in events] != list(range(1, len(events) + 1)):
        raise ValueError("Trace sequence is incomplete")
    for event in events:
        datetime.fromisoformat(event["time"])
    trip, problem = parse_request(events[0]["original_input"])
    if problem or trip is None:
        raise ValueError("Trace contains invalid input")
    tools = TravelTools(trip)
    calls = {}
    seen_call_ids = set()
    seen_names = set()
    center_failure_iteration = None
    recovered = False
    responses = [event for event in events if event["event"] == "model_response"]
    if not responses or any(not event["response_id"].startswith("resp_")
                            or event["model"] == "offline-fake" for event in responses):
        raise ValueError("Missing real API response metadata")
    for event in events:
        if event["event"] == "tool_call":
            if event["call_id"] in seen_call_ids:
                raise ValueError("Duplicate tool call ID")
            seen_call_ids.add(event["call_id"])
            calls[event["call_id"]] = event
            seen_names.add(event["name"])
        elif event["event"] == "tool_result":
            call = calls.pop(event["call_id"])
            if call["name"] != event["name"]:
                raise ValueError("Tool result name mismatch")
            arguments = call["arguments"]
            encoded = arguments if isinstance(arguments, str) else json.dumps(arguments)
            replayed = tools.dispatch(call["name"], encoded)
            if replayed != event["result"]:
                raise ValueError("Recorded tool result differs from deterministic replay")
            if call["name"] == "lookup_lodging" and isinstance(arguments, dict):
                if arguments["area"] == "center" and replayed["status"] == "no_results":
                    center_failure_iteration = call["iteration"]
                if (arguments["area"] == "outer" and replayed["status"] == "ok"
                        and center_failure_iteration is not None
                        and call["iteration"] > center_failure_iteration):
                    recovered = True
    if calls or not set(TOOL_MODELS) <= seen_names:
        raise ValueError("Missing tool results or one of the five tools")
    final = [event for event in events if event["event"] == "final"]
    if len(final) != 1:
        raise ValueError("Expected one terminal final result")
    plan = PlanResult.model_validate_json(json.dumps(final[0]["result"]))
    if plan.status != "success":
        raise ValueError("The trace did not end in success")
    validate_final(plan, tools.last_assembled, trip)
    if events[-1]["event"] != "termination" or events[-1]["reason"] != "validated_final":
        raise ValueError("Missing clean validated termination")
    if not any(event["event"] == "validation" and event["valid"]
               and event["scope"] == "business_and_schema" for event in events):
        raise ValueError("Missing successful business validation")
    if require_recovery and not recovered:
        raise ValueError("Expected a subsequent model decision to recover center -> outer")
    return {"trace": str(path), "status": plan.status, "model_responses": len(responses),
            "total_cost_cents": plan.total_cost_cents, "budget_cents": plan.budget_cents,
            "recovery": recovered}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", default=[Path("traces/run_1.jsonl"), Path("traces/run_2.jsonl")])
    args = parser.parse_args()
    if len(args.paths) != 2:
        parser.error("Provide exactly two paths: normal, then recovery")
    try:
        for index, path in enumerate(args.paths):
            print(json.dumps(verify(path, require_recovery=index == 1)))
    except (OSError, ValueError, KeyError, TypeError):
        print("Trace verification failed: files are missing, incomplete, unsuccessful or inconsistent.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

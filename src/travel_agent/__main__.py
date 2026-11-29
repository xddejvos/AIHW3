"""Command-line entry point. API credentials are only read at runtime."""

import argparse
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from travel_agent.agent import finish, run_agent
from travel_agent.models import PlanResult
from travel_agent.tools import TravelTools
from travel_agent.tracing import Trace, redact
from travel_agent.validation import parse_request, terminal_result


def money(cents: int) -> str:
    return f"{cents // 100}.{cents % 100:02d} EUR"


def print_plan(plan: PlanResult) -> None:
    print(f"Status: {plan.status} | Travel data: MOCK (not live)")
    if plan.status != "success":
        print(redact(plan.question or plan.reason))
        return
    print(f"{plan.destination}: {plan.start_date} to {plan.end_date}, {plan.travelers} traveler(s)")
    print(f"Flight: {plan.selected_flight.id}; lodging: {plan.selected_lodging.name} ({plan.selected_lodging.nights} nights)")
    for day in plan.days:
        print(f"\n{day.date}: {day.weather.condition}, {day.weather.temperature_c} C (mock)")
        for item in day.schedule:
            print(f"  {item.start}-{item.end} {item.title}: {money(item.cost_cents)}")
        print(f"  Day subtotal (excluding flight/lodging): {money(day.daily_cost_cents)}")
    print("\nCost breakdown:")
    for name, cents in plan.costs.model_dump().items():
        print(f"  {name}: {money(cents)}")
    print(f"Total: {money(plan.total_cost_cents)} / budget: {money(plan.budget_cents)}")
    print(f"Remaining: {money(plan.remaining_cents)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plan a trip using OpenAI and explicitly mock travel data.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--trace", required=True, type=Path, help="New JSONL path; existing files are never overwritten")
    parser.add_argument("--output", type=Path, help="Optional new final JSON file")
    args = parser.parse_args()
    load_dotenv(Path.cwd() / ".env", override=False)
    model = os.getenv("OPENAI_MODEL", "gpt-5-mini").strip() or "gpt-5-mini"
    try:
        if args.output and (args.output.exists() or args.output.resolve() == args.trace.resolve()):
            print("Choose a new --output path distinct from --trace.", file=sys.stderr)
            return 2
        raw = args.input.read_text(encoding="utf-8-sig")
        with Trace(args.trace) as trace:
            trace.emit("run_start", model=model, input_file=str(args.input), original_input=raw,
                       mode="live_api", travel_data="mock")
            trip, problem = parse_request(raw)
            if problem is not None:
                result = finish(trace, problem, "input_validation")
            elif trip is not None:
                preflight = TravelTools(trip).preflight()
                if preflight:
                    result = finish(trace, terminal_result(*preflight, trip), "unsupported_request")
                elif not os.getenv("OPENAI_API_KEY", "").strip():
                    result = finish(trace, terminal_result("unable_to_plan",
                                    "OPENAI_API_KEY is missing. Set it locally; never paste it into a trace or Git.", trip), "missing_api_key")
                else:
                    try:
                        with OpenAI(timeout=90.0, max_retries=1) as client:
                            result = run_agent(trip, client, trace, model=model)
                    except KeyboardInterrupt:
                        result = finish(trace, terminal_result("unable_to_plan", "Run interrupted by user.", trip), "interrupted")
            else:
                raise RuntimeError("Request validation returned no result")
            print_plan(result)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                with args.output.open("x", encoding="utf-8") as stream:
                    json.dump(redact(result.model_dump(mode="json")), stream, ensure_ascii=False, indent=2)
                print(f"Final JSON: {args.output}")
            return 0 if result.status == "success" else 2
    except (OSError, UnicodeError):
        print("Cannot read input or create output/trace. Check paths and permissions; existing files are protected.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

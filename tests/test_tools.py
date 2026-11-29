import json

import pytest

from travel_agent.models import PlanResult
from travel_agent.tools import TravelTools
from travel_agent.validation import parse_request, validate_final, validate_plan
from tests.helpers import lookup_arguments, prepare


def test_deterministic_total_and_nights(trip):
    tools = TravelTools(trip)
    args = prepare(tools)
    result = tools.dispatch("assemble_itinerary", json.dumps(args))
    assert result["status"] == "ok"
    plan = PlanResult.model_validate_json(json.dumps(result["data"]))
    assert len(plan.days) == 3
    assert plan.selected_lodging.nights == 2
    assert plan.total_cost_cents == 48000  # 180 + 180 + 105 + 15 EUR
    assert plan.remaining_cents == 22000
    assert all(day.daily_cost_cents == 4000 for day in plan.days)
    validate_plan(plan, trip)


def test_budget_boundary_and_repair(normal_payload):
    normal_payload["budget"] = 479.99
    trip, _ = parse_request(json.dumps(normal_payload))
    tools = TravelTools(trip)
    args = prepare(tools)
    failed = tools.dispatch("assemble_itinerary", json.dumps(args))
    assert failed["code"] == "over_budget"
    assert failed["data"]["over_budget_cents"] == 1
    assert tools.last_assembled is None
    lodging_args = lookup_arguments(trip, "outer", 25000)["lookup_lodging"]
    assert tools.dispatch("lookup_lodging", json.dumps(lodging_args))["status"] == "ok"
    args["lodging_id"] = "PAR-OUTER"
    assert tools.dispatch("assemble_itinerary", json.dumps(args))["status"] == "ok"


def test_exact_budget_is_valid(normal_payload):
    normal_payload["budget"] = 480
    trip, _ = parse_request(json.dumps(normal_payload))
    tools = TravelTools(trip)
    args = prepare(tools)
    result = tools.dispatch("assemble_itinerary", json.dumps(args))
    assert result["data"]["remaining_cents"] == 0


def test_lodging_no_results_does_not_switch_area(recovery_trip):
    tools = TravelTools(recovery_trip)
    args = lookup_arguments(recovery_trip, "center", 10000)["lookup_lodging"]
    assert tools.dispatch("lookup_lodging", json.dumps(args))["status"] == "no_results"
    assert not tools.lodgings
    args["area"] = "outer"
    result = tools.dispatch("lookup_lodging", json.dumps(args))
    assert result["data"][0]["total_price_cents"] == 7000


@pytest.mark.parametrize("days,travelers", [(1, 1), (1, 2), (3, 2), (7, 1)])
def test_party_size_and_trip_length(normal_payload, days, travelers):
    normal_payload.update(end_date=f"2027-05-{9 + days:02d}", travelers=travelers,
                          budget=5000, lodging_max_total=3000)
    trip, _ = parse_request(json.dumps(normal_payload))
    tools = TravelTools(trip)
    result = tools.dispatch("assemble_itinerary", json.dumps(prepare(tools, limit=300000)))
    assert result["status"] == "ok"
    plan = tools.last_assembled
    assert plan.selected_lodging.nights == days - 1
    assert plan.total_cost_cents == (18000 + (days - 1) * 9000 + days * 4000) * travelers


@pytest.mark.parametrize("mutation", ["missing_day", "duplicate_day", "unknown_id", "duplicate_activity", "closed_day", "too_many"])
def test_invalid_selections(trip, mutation):
    tools = TravelTools(trip)
    args = prepare(tools)
    if mutation == "missing_day":
        args["days"].pop()
    elif mutation == "duplicate_day":
        args["days"][1]["date"] = args["days"][0]["date"]
    elif mutation == "unknown_id":
        args["flight_id"] = "invented"
    elif mutation == "duplicate_activity":
        args["days"][0]["activity_ids"] = ["PAR-PARK", "PAR-PARK"]
    elif mutation == "closed_day":
        args["days"][1]["activity_ids"] = ["PAR-ART"]
    else:
        args["days"][0]["activity_ids"] = ["PAR-PARK", "PAR-ART", "PAR-OLD"]
    assert tools.dispatch("assemble_itinerary", json.dumps(args))["status"] == "invalid_input"


def test_interests_and_pace_change_results(recovery_trip):
    tools = TravelTools(recovery_trip)
    args = lookup_arguments(recovery_trip)["lookup_attractions"]
    result = tools.dispatch("lookup_attractions", json.dumps(args))
    ids = [item["id"] for item in result["data"]["activities"]]
    assert "ROM-RUINS" not in ids  # Too long for relaxed pace
    assert "ROM-MARKET" not in ids  # Not one of the requested interests
    assert "ROM-PARK" in ids


def test_final_cannot_invent_prices_or_activities(trip):
    tools = TravelTools(trip)
    args = prepare(tools)
    tools.dispatch("assemble_itinerary", json.dumps(args))
    original = tools.last_assembled
    with pytest.raises(ValueError, match="assemble_itinerary"):
        validate_final(original, None, trip)
    forged = original.model_copy(deep=True)
    forged.days[0].activities[0].name = "Invented attraction"
    with pytest.raises(ValueError, match="unchanged"):
        validate_final(forged, original, trip)
    forged = original.model_copy(deep=True)
    forged.total_cost_cents -= 1
    with pytest.raises(ValueError, match="add up"):
        validate_final(forged, original, trip)


@pytest.mark.parametrize("name,args", [("delete_files", "{}"), ("lookup_weather", "{"),
                                      ("lookup_weather", "[]"), ("lookup_weather", "{}")])
def test_bad_tool_calls_are_recoverable(trip, name, args):
    result = TravelTools(trip).dispatch(name, args)
    assert result["status"] == "invalid_input"


def test_request_cannot_be_silently_changed(trip):
    tools = TravelTools(trip)
    args = lookup_arguments(trip)["lookup_flights"]
    args["travelers"] = 2
    assert tools.dispatch("lookup_flights", json.dumps(args))["status"] == "invalid_input"


@pytest.mark.parametrize("change,status", [({"destination": "Tokyo"}, "unable_to_plan"),
                                         ({"origin": "Berlin"}, "unable_to_plan"),
                                         ({"preferences": {"dietary": ["nut-free"]}}, "needs_clarification")])
def test_unsupported_requests(normal_payload, change, status):
    normal_payload.update(change)
    trip, _ = parse_request(json.dumps(normal_payload))
    assert TravelTools(trip).preflight()[0] == status

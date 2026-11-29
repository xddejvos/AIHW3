import json

import pytest
from pydantic import ValidationError

from travel_agent.models import PlanResult
from travel_agent.validation import parse_request, terminal_result


@pytest.mark.parametrize("field,value", [
    ("start_date", "2027-05-13"), ("end_date", "2027-05-30"),
    ("start_date", "2027-02-30"), ("start_date", 1800000000),
    ("start_date", "2027-W19-1"), ("end_date", "9999-12-31"),
    ("start_date", "2027-05-10T00:00:00"), ("budget", 0), ("budget", -1),
    ("budget", "100"), ("budget", True), ("budget", None), ("budget", 1.001),
    ("budget", float("inf")), ("budget", float("nan")),
    ("travelers", 0), ("travelers", -1), ("travelers", True), ("travelers", "2"),
    ("travelers", 1.5), ("travelers", 9), ("destination", "   "),
    ("preferences", {"pace": "fast"}),
])
def test_invalid_input_requires_clarification(normal_payload, field, value):
    normal_payload[field] = value
    trip, problem = parse_request(json.dumps(normal_payload))
    assert trip is None
    assert problem.status == "needs_clarification"
    assert problem.question.count("?") == 1


@pytest.mark.parametrize("raw", ["{", "[]", "null", "{}"])
def test_missing_and_malformed_input(raw):
    assert parse_request(raw)[1].status == "needs_clarification"


def test_defaults_and_inclusive_dates(normal_payload):
    for key in ("origin", "travelers", "currency", "preferences"):
        normal_payload.pop(key)
    trip, problem = parse_request(json.dumps(normal_payload))
    assert problem is None
    assert (trip.origin, trip.travelers, trip.currency) == ("Prague", 1, "EUR")
    assert len(trip.dates) == 3
    assert trip.preferences.pace == "balanced"


def test_currency_needs_explicit_eur_budget(normal_payload):
    normal_payload["currency"] = "CZK"
    trip, problem = parse_request(json.dumps(normal_payload))
    assert problem.status == "needs_clarification"
    assert problem.question == "What is your budget in EUR?"


def test_final_status_schema(trip):
    result = terminal_result("unable_to_plan", "No matching offer", trip)
    assert PlanResult.model_validate_json(result.model_dump_json()) == result
    invalid = result.model_dump(mode="json")
    invalid["status"] = "success"
    with pytest.raises(ValidationError):
        PlanResult.model_validate_json(json.dumps(invalid))

import json

import pytest
from openai import APIConnectionError
import httpx2

from travel_agent.agent import INSTRUCTIONS, run_agent
from travel_agent.tracing import Trace
from tests.helpers import FakeClient, call, final_from_assembly, lookup_arguments, response


def test_recovery_is_a_new_model_decision(recovery_trip):
    trip = recovery_trip
    initial = lookup_arguments(trip, "center", 10000)

    def retry_lodging(request):
        assert request["previous_response_id"] == "resp_lookup"
        outputs = {item["call_id"]: json.loads(item["output"]) for item in request["input"]}
        assert outputs["lookup_lodging"]["status"] == "no_results"
        assert len(outputs) == 4
        args = lookup_arguments(trip, "outer", 10000)["lookup_lodging"]
        return response([call("lookup_lodging", args, "retry")], response_id="resp_retry")

    assembly = {"flight_id": "ROME-RT-2027-05-10-2027-05-12-1", "lodging_id": "ROM-OUTER",
                "days": [{"date": str(day), "activity_ids": ["ROM-PARK"]} for day in trip.dates]}
    client = FakeClient([
        response([call(name, args, name) for name, args in initial.items()], response_id="resp_lookup"),
        retry_lodging,
        response([call("assemble_itinerary", assembly, "assemble")]),
        final_from_assembly,
    ])
    trace = Trace()
    result = run_agent(trip, client, trace)
    assert result.status == "success"
    assert result.total_cost_cents == 33000
    assert result.costs.local_transport_cents == 3000
    assert all(request["instructions"] == INSTRUCTIONS for request in client.requests)
    assert all(request["text"]["format"]["strict"] for request in client.requests)
    events = [event for event in trace.events if event["event"] == "tool_result"]
    assert [event["result"]["status"] for event in events] == ["ok", "ok", "no_results", "ok", "ok", "ok"]
    assert trace.events[-1]["reason"] == "validated_final"


def test_malformed_arguments_stop_after_three_failures(trip):
    client = FakeClient([response([call("lookup_weather", "{")])] * 3)
    trace = Trace()
    result = run_agent(trip, client, trace)
    assert result.status == "unable_to_plan"
    assert trace.events[-1]["reason"] == "repeated_failure"
    assert len(client.requests) == 3
    for request in client.requests[1:]:
        assert request["input"][0]["call_id"] == "call_1"
        assert json.loads(request["input"][0]["output"])["code"] == "invalid_arguments"


def test_iteration_limit_for_invalid_final(trip):
    client = FakeClient([response(text="{}"), response(text="{}")])
    trace = Trace()
    assert run_agent(trip, client, trace, max_iterations=2).status == "unable_to_plan"
    assert trace.events[-1]["reason"] == "iteration_limit"
    assert "Validation failed" in client.requests[1]["input"][0]["content"]


def test_success_without_assembly_is_rejected(trip):
    from travel_agent.tools import TravelTools
    from tests.helpers import prepare
    tools = TravelTools(trip)
    tools.dispatch("assemble_itinerary", json.dumps(prepare(tools)))
    client = FakeClient([response(text=tools.last_assembled.model_dump_json())])
    trace = Trace()
    assert run_agent(trip, client, trace, max_iterations=1).status == "unable_to_plan"
    assert any("assemble_itinerary" in event.get("message", "") for event in trace.events)


def test_invalid_final_can_be_repaired(trip):
    assembly = {"flight_id": "PARIS-RT-2027-05-10-2027-05-12-1", "lodging_id": "PAR-CENTER",
                "days": [{"date": str(day), "activity_ids": ["PAR-PARK"]} for day in trip.dates]}
    canonical = {}

    def wrong_final(request):
        canonical.update(json.loads(request["input"][0]["output"])["data"])
        forged = {**canonical, "total_cost_cents": canonical["total_cost_cents"] - 1}
        return response(text=json.dumps(forged))

    def repaired_final(request):
        assert "Validation failed" in request["input"][0]["content"]
        return response(text=json.dumps(canonical))

    client = FakeClient([
        response([call(name, args, name) for name, args in lookup_arguments(trip, limit=25000).items()]),
        response([call("assemble_itinerary", assembly)]), wrong_final, repaired_final,
    ])
    trace = Trace()
    result = run_agent(trip, client, trace)
    assert result.status == "success"
    assert result.total_cost_cents == 48000
    assert len([event for event in trace.events if event["event"] == "validation" and not event["valid"]]) == 1


def test_bad_arguments_can_be_corrected(trip):
    from travel_agent.validation import terminal_result
    client = FakeClient([
        response([call("lookup_weather", "{")]),
        response([call("lookup_weather", lookup_arguments(trip)["lookup_weather"])]),
        response(text=terminal_result("unable_to_plan", "Test stops after recovery", trip).model_dump_json()),
    ])
    trace = Trace()
    run_agent(trip, client, trace)
    assert [event["result"]["status"] for event in trace.events if event["event"] == "tool_result"] == ["invalid_input", "ok"]
    assert trace.events[-1]["reason"] == "validated_final"


@pytest.mark.parametrize("kind,reason", [("incomplete", "incomplete_response"), ("refusal", "refusal"), ("api", "api_error")])
def test_clean_api_termination(trip, kind, reason):
    if kind == "api":
        step = APIConnectionError(request=httpx2.Request("POST", "https://api.openai.com/v1/responses"))
    elif kind == "refusal":
        step = response([{"type": "message", "id": "msg", "role": "assistant", "status": "completed",
                          "content": [{"type": "refusal", "refusal": "No"}]}])
    else:
        step = response(status="incomplete")
    trace = Trace()
    assert run_agent(trip, FakeClient([step]), trace).status == "unable_to_plan"
    assert trace.events[-1]["reason"] == reason


def test_trace_redacts_credentials_and_preserves_sequence(tmp_path, monkeypatch):
    secret = "not-a-real-credential-for-test"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    path = tmp_path / "trace.jsonl"
    with Trace(path) as trace:
        trace.emit("test", api_key=secret, nested={"value": secret}, input="sk-example123456789")
        trace.emit("done")
    raw = path.read_text(encoding="utf-8")
    assert secret not in raw and "sk-example123456789" not in raw
    assert [json.loads(line)["sequence"] for line in raw.splitlines()] == [1, 2]
    with pytest.raises(FileExistsError):
        Trace(path)

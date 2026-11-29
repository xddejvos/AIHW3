import json
from types import SimpleNamespace

from openai.types.responses import Response


def lookup_arguments(trip, area="center", limit=100000):
    shared = {"destination": trip.destination, "start_date": str(trip.start_date),
              "end_date": str(trip.end_date), "travelers": trip.travelers}
    return {
        "lookup_weather": {"destination": trip.destination, "dates": list(map(str, trip.dates))},
        "lookup_flights": {"origin": trip.origin, **shared},
        "lookup_lodging": {**shared, "area": area, "max_total_price": limit},
        "lookup_attractions": {"destination": trip.destination, "dates": list(map(str, trip.dates)),
                               "interests": trip.preferences.interests, "pace": trip.preferences.pace},
    }


def prepare(tools, area="center", limit=25000):
    for name, args in lookup_arguments(tools.trip, area, limit).items():
        assert tools.dispatch(name, json.dumps(args))["status"] == "ok"
    activity_id = "PAR-PARK" if tools.trip.destination == "Paris" else "ROM-PARK"
    return {"flight_id": next(iter(tools.flights)), "lodging_id": next(iter(tools.lodgings)),
            "days": [{"date": str(day), "activity_ids": [activity_id]} for day in tools.trip.dates]}


def call(name, arguments, call_id="call_1"):
    return {"type": "function_call", "id": "fc_" + call_id, "call_id": call_id,
            "name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments),
            "status": "completed"}


def response(output=None, text=None, status="completed", response_id="resp_test"):
    if text is not None:
        output = [{"type": "message", "id": "msg_test", "role": "assistant", "status": "completed",
                   "content": [{"type": "output_text", "text": text, "annotations": []}]}]
    return Response.model_validate({
        "id": response_id, "created_at": 1, "object": "response", "model": "offline-fake",
        "status": status, "output": output or [], "parallel_tool_calls": True,
        "tool_choice": "auto", "tools": [], "error": None, "incomplete_details": None,
        "instructions": None, "metadata": {}, "temperature": 1, "top_p": 1, "usage": None,
    })


class FakeClient:
    def __init__(self, steps):
        self.steps = iter(steps)
        self.requests = []
        self.responses = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.requests.append(kwargs)
        step = next(self.steps)
        if isinstance(step, Exception):
            raise step
        return step(kwargs) if callable(step) else step


def final_from_assembly(request):
    tool_output = json.loads(request["input"][0]["output"])
    assert tool_output["status"] == "ok", tool_output
    return response(text=json.dumps(tool_output["data"]))

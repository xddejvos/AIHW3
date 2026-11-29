import json
from pathlib import Path

import pytest

from travel_agent.validation import parse_request


@pytest.fixture
def normal_payload():
    return json.loads(Path("examples/trip_normal.json").read_text(encoding="utf-8"))


@pytest.fixture
def trip(normal_payload):
    request, problem = parse_request(json.dumps(normal_payload))
    assert problem is None
    return request


@pytest.fixture
def recovery_trip():
    request, problem = parse_request(Path("examples/trip_recovery.json").read_text(encoding="utf-8"))
    assert problem is None
    return request


@pytest.fixture(autouse=True)
def forbid_live_api(monkeypatch):
    from openai.resources.responses import Responses

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline tests must never call the OpenAI API")

    monkeypatch.setattr(Responses, "create", forbidden)

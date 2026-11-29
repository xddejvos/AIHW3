import json
import sys

from travel_agent.__main__ import main


def test_missing_key_has_clean_terminal_trace(tmp_path, normal_payload, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    source = tmp_path / "trip.json"
    trace = tmp_path / "trace.jsonl"
    output = tmp_path / "plan.json"
    source.write_text(json.dumps(normal_payload), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["travel_agent", "--input", str(source), "--trace", str(trace),
                                    "--output", str(output)])
    assert main() == 2
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["reason"] == "missing_api_key"
    assert not any(event["event"] == "model_request" for event in events)
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "unable_to_plan"
    assert "OPENAI_API_KEY is missing" in capsys.readouterr().out


def test_bad_input_does_not_require_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "trip.json"
    trace = tmp_path / "trace.jsonl"
    source.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["travel_agent", "--input", str(source), "--trace", str(trace)])
    assert main() == 2
    events = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert events[-1]["reason"] == "input_validation"


def test_existing_trace_is_preserved(tmp_path, monkeypatch):
    source = tmp_path / "trip.json"
    trace = tmp_path / "trace.jsonl"
    source.write_text("{}", encoding="utf-8")
    trace.write_text("existing", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["travel_agent", "--input", str(source), "--trace", str(trace)])
    assert main() == 2
    assert trace.read_text(encoding="utf-8") == "existing"

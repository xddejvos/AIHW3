# Homework 3 — Travel Planner Agent (Option A)

This Python agent plans a daily trip from the destination, dates, budget and preferences. It uses OpenAI's Responses API to choose tools. Flights, hotels, activities, food estimates and weather come from a local **mock catalog**, not live services.

## Architecture

```mermaid
flowchart LR
    Input[Trip JSON] --> Agent[Python agent loop]
    Agent <--> API[OpenAI Responses API]
    Agent --> Tools[Five local tools]
    Data[Mock catalog] --> Tools
    Tools --> Agent
    Agent --> Check[Validate plan and budget]
    Check --> Result[Itinerary and trace]
```

The model chooses the next tool. Python validates its arguments, runs the tool and returns the result with the same `call_id`. The model can replan after an error or empty result. The loop has limits and stops cleanly. Python builds the final itinerary, calculates costs in EUR cents and checks that the plan matches the verified tool results and budget.

## Tools

| Tool | Purpose |
| --- | --- |
| `lookup_weather` | Mock weather for each date. |
| `lookup_flights` | Mock return flight and total price for all travelers. |
| `lookup_lodging` | Hotel search for one requested area and price limit. |
| `lookup_attractions` | Activities filtered by interests, opening days and pace. |
| `assemble_itinerary` | Daily schedule, meal and transport estimates, and verified total. |

Tools return `ok`, `no_results`, `invalid_input` or `error`. They do not book travel or use live travel services.

## Install and configure

Requires Python 3.11 or newer. Run in Windows PowerShell from the project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[dev]'
Copy-Item .env.example .env  # only if .env does not already exist
notepad .env
```

Set `OPENAI_API_KEY` in `.env`; never commit or share it. The default model is `gpt-5-mini`. Set `OPENAI_MODEL` in `.env` to use another model compatible with Responses function calling and Structured Outputs. API calls may use paid credit.

## Input and examples

Required fields: `destination`, `start_date`, `end_date` and positive `budget` in EUR. Dates use `YYYY-MM-DD`, both dates are included, and trips last 1–7 days. Defaults: `origin=Prague`, `travelers=1`, `currency=EUR`, and `preferences.pace=balanced`. Interests and dietary preferences default to empty lists. Supported cities are Paris and Rome; supported diets are vegetarian, vegan and gluten-free. Other currencies require an EUR budget; no exchange rate is invented.

Example inputs: [Paris](examples/trip_normal.json) and [Rome recovery](examples/trip_recovery.json). Rome's EUR 100 hotel limit rules out the EUR 220 central hotel for two nights. The agent searches the outer area in a separate tool call; that hotel costs EUR 70 and has higher transport costs.

## Run and test

Trace paths must be new; existing files are never overwritten.

```powershell
.\.venv\Scripts\python.exe -m travel_agent --input examples/trip_normal.json --trace traces/normal_new.jsonl --output outputs/normal.json
.\.venv\Scripts\python.exe -m travel_agent --input examples/trip_recovery.json --trace traces/recovery_new.jsonl --output outputs/recovery.json
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/verify_traces.py
```

Tests use a fake API client and cost no API credit. The verifier replays the saved submission traces against the catalog without making API requests.

## Successful run traces

- [Paris normal run](traces/run_1.jsonl): success, EUR 500 of EUR 700.
- [Rome recovery run](traces/run_2.jsonl): success, EUR 330 of EUR 400, with `no_results` followed by an explicit search in another area.

The repository also includes [a Paris rerun](traces/normal_rerun.jsonl) and [a Rome recovery rerun](traces/recovery_rerun.jsonl). Traces include model responses, tool calls/results, final output, validation and termination. They do not contain private model reasoning or API keys. The model runs used OpenAI API; travel data is mock.

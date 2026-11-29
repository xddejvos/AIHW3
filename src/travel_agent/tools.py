"""Five callable tools; only this module chooses prices and constructs schedules."""

import json
import sys
from datetime import date
from pathlib import Path
from typing import Literal, TypedDict

from pydantic import BaseModel, ValidationError

from travel_agent.models import (
    PACE_LIMITS, Activity, AssembleArgs, AttractionArgs, CostBreakdown, DayPlan,
    Flight, FlightArgs, Lodging, LodgingArgs, Meals, PlanResult, ScheduleItem,
    Pace, TripRequest, Weather, WeatherArgs,
)
from travel_agent.validation import minutes, validate_plan

TRANSPORT_PER_PERSON_CENTS = {"center": 500, "outer": 1000}
DIETARY_SUPPLEMENT_CENTS = 500
ACTIVITY_STARTS = ["10:45", "14:00", "16:00"]


class SelectionData(TypedDict):
    date: date
    activity_ids: list[str]


def load_catalog() -> dict:
    local = Path(__file__).resolve().parents[2] / "data" / "mock_travel_data.json"
    installed = Path(sys.prefix) / "share" / "travel-agent" / "mock_travel_data.json"
    return json.loads((local if local.is_file() else installed).read_text(encoding="utf-8"))


def outcome(status: str, data: object = None, code: str | None = None,
            message: str | None = None) -> dict:
    return {"status": status, "source": "mock", "currency": "EUR",
            "price_unit": "EUR cents, total for all travelers",
            "data": data, "code": code, "message": message}


TOOL_MODELS: dict[str, type[BaseModel]] = {
    "lookup_weather": WeatherArgs,
    "lookup_flights": FlightArgs,
    "lookup_lodging": LodgingArgs,
    "lookup_attractions": AttractionArgs,
    "assemble_itinerary": AssembleArgs,
}
TOOL_DESCRIPTIONS = {
    "lookup_weather": "Get deterministic mock weather for every requested date, never a real forecast.",
    "lookup_flights": "Get mock round-trip flights with total prices for all travelers in EUR cents.",
    "lookup_lodging": "Search exactly the requested area within max_total_price (EUR CENTS). On no_results explicitly try outer or revise the limit within user constraints.",
    "lookup_attractions": "Get mock activities matching interests and pace, with opening weekdays (Monday=0), durations, and party prices.",
    "assemble_itinerary": "Build and validate a budgeted schedule from previously returned IDs. Supply every date exactly once with 1 to pace limit activities. Prices, meals and transport are calculated by Python. Repair invalid_input and retry; on ok copy data as final JSON unchanged.",
}


def tool_definitions() -> list[dict]:
    return [{"type": "function", "name": name, "description": TOOL_DESCRIPTIONS[name],
             "strict": True, "parameters": model.model_json_schema()}
            for name, model in TOOL_MODELS.items()]


class TravelTools:
    def __init__(self, trip: TripRequest):
        self.trip = trip
        self.catalog = load_catalog()
        self.city = self.catalog["destinations"].get(trip.destination)
        self.flights: dict[str, Flight] = {}
        self.lodgings: dict[str, Lodging] = {}
        self.activities: dict[str, Activity] = {}
        self.weather: dict[str, Weather] = {}
        self.last_assembled: PlanResult | None = None

    def preflight(self) -> tuple[Literal["needs_clarification", "unable_to_plan"], str] | None:
        if self.city is None:
            return "unable_to_plan", "The mock catalog supports Paris and Rome only."
        if self.trip.origin != "Prague":
            return "unable_to_plan", "The mock catalog has departures from Prague only."
        if not set(self.trip.preferences.dietary) <= set(self.catalog["supported_dietary"]):
            return "needs_clarification", "Can you use only the supported dietary options: vegetarian, vegan, gluten-free?"
        return None

    def dispatch(self, name: str, arguments: str) -> dict:
        model = TOOL_MODELS.get(name)
        if model is None:
            return outcome("invalid_input", code="unknown_tool", message="Choose one of the five declared tools.")
        try:
            args = model.model_validate_json(arguments)
        except ValidationError as exc:
            fields = [".".join(map(str, error["loc"])) or "arguments" for error in exc.errors()]
            return outcome("invalid_input", code="invalid_arguments",
                           message=f"Correct JSON types or required fields: {', '.join(fields)}")
        try:
            self._match_request(args)
            if self.city is None:
                return outcome("no_results", [], code="unsupported_destination", message="Supported destinations: Paris, Rome.")
            handlers = {
                "lookup_weather": self.lookup_weather,
                "lookup_flights": self.lookup_flights,
                "lookup_lodging": self.lookup_lodging,
                "lookup_attractions": self.lookup_attractions,
                "assemble_itinerary": self.assemble_itinerary,
            }
            return handlers[name](**args.model_dump())
        except ValueError as exc:
            return outcome("invalid_input", code="invalid_plan", message=str(exc))
        except Exception:
            # Tool failures are recoverable; do not expose exception contents or secrets.
            return outcome("error", code="tool_error", message="Tool failed internally; revise the request or stop with unable_to_plan.")

    def _match_request(self, args: BaseModel) -> None:
        values = args.model_dump()
        for field in ("destination", "origin", "start_date", "end_date", "travelers"):
            if field in values and values[field] != getattr(self.trip, field):
                raise ValueError(f"{field} must match the original request")
        if "dates" in values and values["dates"] != self.trip.dates:
            raise ValueError("dates must include all requested days in order")
        if "interests" in values and values["interests"] != self.trip.preferences.interests:
            raise ValueError("Use the original interests")
        if "pace" in values and values["pace"] != self.trip.preferences.pace:
            raise ValueError("Use the original pace")

    def lookup_weather(self, destination: str, dates: list[date]) -> dict:
        for day in dates:
            weather = Weather(date=day, condition=self.city["weather"][day.toordinal() % 3],
                              temperature_c=self.city["temperature_c"], source="mock")
            self.weather[day.isoformat()] = weather
        return outcome("ok", [self.weather[day.isoformat()].model_dump(mode="json") for day in dates])

    def lookup_flights(self, origin: str, destination: str, start_date: date,
                       end_date: date, travelers: int) -> dict:
        flight = Flight(
            id=f"{destination.upper()}-RT-{start_date}-{end_date}-{travelers}",
            origin=origin, destination=destination, departure_date=start_date, return_date=end_date,
            outbound_departure="06:00", outbound_arrival="09:00", return_departure="21:00",
            return_arrival="23:00", travelers=travelers, currency="EUR",
            total_price_cents=self.city["flight_per_person_cents"] * travelers, source="mock",
        )
        self.flights[flight.id] = flight
        return outcome("ok", [flight.model_dump(mode="json")])

    def lookup_lodging(self, destination: str, start_date: date, end_date: date,
                       travelers: int, area: Literal["center", "outer"], max_total_price: int) -> dict:
        if self.trip.lodging_max_total is not None and max_total_price > int(self.trip.lodging_max_total * 100):
            raise ValueError("Do not increase the user's lodging_max_total limit")
        nights = (end_date - start_date).days
        found = []
        for item in self.city["lodging"]:
            nightly = item["night_per_person_cents"] * travelers
            if item["area"] != area or nightly * nights > max_total_price:
                continue
            lodging = Lodging(
                id=item["id"], name=item["name"], destination=destination, area=area,
                check_in=start_date, check_out=end_date, nights=nights, travelers=travelers,
                nightly_price_cents=nightly, total_price_cents=nightly * nights,
                currency="EUR", source="mock",
            )
            self.lodgings[lodging.id] = lodging
            found.append(lodging.model_dump(mode="json"))
        if not found:
            return outcome("no_results", [], "no_lodging", "Try area='outer' explicitly, or revise the limit only if permitted by the user.")
        return outcome("ok", found)

    def lookup_attractions(self, destination: str, dates: list[date],
                           interests: list[str], pace: Pace) -> dict:
        desired = {interest.lower() for interest in interests}
        found = []
        for item in self.city["activities"]:
            if desired and not desired.intersection(item["tags"]):
                continue
            if not any(day.weekday() in item["open_weekdays"] for day in dates):
                continue
            if pace == "relaxed" and item["duration_minutes"] > 75:
                continue
            activity = Activity(**{**item, "price_cents": item["price_cents"] * self.trip.travelers,
                                   "currency": "EUR", "source": "mock"})
            self.activities[activity.id] = activity
            found.append(activity.model_dump(mode="json"))
        if not found:
            return outcome("no_results", [], "no_attractions", "Ask the user to change interests; do not invent activities.")
        return outcome("ok", {"max_activities_per_day": PACE_LIMITS[pace], "activities": found})

    def assemble_itinerary(self, flight_id: str, lodging_id: str, days: list[SelectionData]) -> dict:
        self.last_assembled = None
        flight, lodging = self.flights.get(flight_id), self.lodgings.get(lodging_id)
        if flight is None or lodging is None:
            raise ValueError("Look up and select valid flight and lodging IDs first")
        if [day["date"] for day in days] != self.trip.dates:
            raise ValueError("Supply exactly one entry per requested date in order")
        if len(self.weather) != len(days):
            raise ValueError("Look up weather for every trip day first")
        food_per_person = self.city["food_per_person_day_cents"]
        if self.trip.preferences.dietary:
            food_per_person += DIETARY_SUPPLEMENT_CENTS
        food = food_per_person * self.trip.travelers
        transport = TRANSPORT_PER_PERSON_CENTS[lodging.area] * self.trip.travelers
        plans = []
        for selection in days:
            ids = selection["activity_ids"]
            if not 1 <= len(ids) <= PACE_LIMITS[self.trip.preferences.pace] or len(ids) != len(set(ids)):
                raise ValueError("Use unique activities each day within the pace limit")
            if any(activity_id not in self.activities for activity_id in ids):
                raise ValueError("Use only IDs returned by lookup_attractions")
            activities = [self.activities[activity_id] for activity_id in ids]
            schedule = []
            for index, activity in enumerate(activities):
                if selection["date"].weekday() not in activity.open_weekdays:
                    raise ValueError("An activity is closed on the selected day; choose another returned ID")
                start = ACTIVITY_STARTS[index]
                end = minutes(start) + activity.duration_minutes
                schedule.append(ScheduleItem(start=start, end=f"{end // 60:02d}:{end % 60:02d}",
                                             kind="activity", title=activity.name,
                                             activity_id=activity.id, cost_cents=activity.price_cents))
            meal_parts = [food // 4, food // 3, food - food // 4 - food // 3]
            dietary = self.trip.preferences.dietary
            description = "Mock daily meal allowance: " + (", ".join(dietary) if dietary else "unrestricted")
            for start, end, title, price in zip(
                ["10:00", "13:00", "18:00"], ["10:30", "14:00", "19:00"],
                ["Breakfast", "Lunch", "Dinner"], meal_parts, strict=True,
            ):
                schedule.append(ScheduleItem(start=start, end=end, kind="meal",
                                             title=f"{title} ({description})", activity_id=None, cost_cents=price))
            schedule.append(ScheduleItem(start="09:00", end="10:00", kind="transport",
                                         title="Local transport / arrival transfer allowance",
                                         activity_id=None, cost_cents=transport))
            if selection["date"] == self.trip.end_date:
                schedule.append(ScheduleItem(start="19:00", end="20:00", kind="transport",
                                             title="Return airport transfer (included in daily allowance)",
                                             activity_id=None, cost_cents=0))
            schedule.sort(key=lambda item: item.start)
            plans.append(DayPlan(
                date=selection["date"], weather=self.weather[selection["date"].isoformat()],
                schedule=schedule, activities=activities,
                meals=Meals(dietary=dietary, description=description, total_cost_cents=food),
                local_transport_cents=transport,
                daily_cost_cents=sum(item.price_cents for item in activities) + food + transport,
            ))
        costs = CostBreakdown(
            round_trip_flights_cents=flight.total_price_cents, lodging_cents=lodging.total_price_cents,
            activities_cents=sum(activity.price_cents for day in plans for activity in day.activities),
            food_cents=food * len(plans), local_transport_cents=transport * len(plans),
        )
        total = sum(costs.model_dump().values())
        if total > self.trip.budget_cents:
            return outcome("invalid_input", {"computed_total_cents": total,
                                              "over_budget_cents": total - self.trip.budget_cents},
                           "over_budget", "Choose cheaper returned activities or search cheaper lodging, then assemble again.")
        plan = PlanResult(
            status="success", destination=self.trip.destination, start_date=self.trip.start_date,
            end_date=self.trip.end_date, currency="EUR", travelers=self.trip.travelers,
            days=plans, selected_flight=flight, selected_lodging=lodging, costs=costs,
            total_cost_cents=total, budget_cents=self.trip.budget_cents,
            remaining_cents=self.trip.budget_cents - total, question=None, reason=None, data_source="mock",
        )
        validate_plan(plan, self.trip)
        self.last_assembled = plan
        return outcome("ok", plan.model_dump(mode="json"))

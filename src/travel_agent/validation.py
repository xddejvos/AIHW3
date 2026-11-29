"""Business validation independent of the language model."""

import json
from decimal import Decimal

from pydantic import ValidationError

from travel_agent.models import PACE_LIMITS, PlanResult, TripRequest


def terminal_result(status: str, message: str, trip: TripRequest | None = None) -> PlanResult:
    return PlanResult.model_validate({
        "status": status,
        "destination": trip.destination if trip else None,
        "start_date": trip.start_date if trip else None,
        "end_date": trip.end_date if trip else None,
        "currency": trip.currency if trip else None,
        "travelers": trip.travelers if trip else None,
        "days": [], "selected_flight": None, "selected_lodging": None,
        "costs": None, "total_cost_cents": None,
        "budget_cents": trip.budget_cents if trip else None,
        "remaining_cents": None,
        "question": message if status == "needs_clarification" else None,
        "reason": message if status == "unable_to_plan" else None,
        "data_source": "mock",
    })


def parse_request(raw: str) -> tuple[TripRequest | None, PlanResult | None]:
    try:
        payload = json.loads(raw, parse_float=Decimal)
        trip = TripRequest.model_validate(payload)
    except (ValueError, ValidationError) as exc:
        field = "input JSON"
        if isinstance(exc, ValidationError):
            field = ".".join(str(part) for part in exc.errors()[0]["loc"]) or "trip dates"
        return None, terminal_result(
            "needs_clarification",
            f"Can you provide a valid {field} (ISO dates, 1–7 days, positive numeric amounts, 1–8 travelers)?",
        )
    if trip.currency != "EUR":
        return trip, terminal_result("needs_clarification", "What is your budget in EUR?", trip)
    return trip, None


def minutes(value: str) -> int:
    hour, minute = map(int, value.split(":"))
    if not 0 <= hour <= 23 or not 0 <= minute <= 59:
        raise ValueError("Invalid clock time")
    return hour * 60 + minute


def validate_plan(plan: PlanResult, trip: TripRequest) -> None:
    if plan.status != "success":
        raise ValueError("Expected an assembled successful plan")
    flight, lodging, costs = plan.selected_flight, plan.selected_lodging, plan.costs
    if flight is None or lodging is None or costs is None:
        raise ValueError("Flight, lodging and costs are required")
    if (plan.destination, plan.start_date, plan.end_date, plan.currency, plan.travelers) != (
        trip.destination, trip.start_date, trip.end_date, trip.currency, trip.travelers
    ):
        raise ValueError("Plan changed the requested trip")
    if [day.date for day in plan.days] != trip.dates:
        raise ValueError("Every requested day must appear exactly once in date order")
    nights = len(trip.dates) - 1
    if (lodging.nights != nights or lodging.check_in != trip.start_date
            or lodging.check_out != trip.end_date or lodging.travelers != trip.travelers
            or lodging.destination != trip.destination
            or lodging.total_price_cents != lodging.nightly_price_cents * nights):
        raise ValueError("Lodging dates, party size or night calculation do not match")
    if (flight.origin != trip.origin or flight.destination != trip.destination
            or flight.travelers != trip.travelers or flight.departure_date != trip.start_date
            or flight.return_date != trip.end_date):
        raise ValueError("Flight does not match the trip")
    activity_total = food_total = transport_total = 0
    for day in plan.days:
        if day.weather.date != day.date:
            raise ValueError("Weather date mismatch")
        if not 1 <= len(day.activities) <= PACE_LIMITS[trip.preferences.pace]:
            raise ValueError("Activity count violates requested pace")
        ids = [activity.id for activity in day.activities]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate activity on one day")
        if any(day.date.weekday() not in activity.open_weekdays for activity in day.activities):
            raise ValueError("Activity is closed on its scheduled day")
        if day.meals.dietary != trip.preferences.dietary:
            raise ValueError("Dietary preferences changed")
        activity_cost = sum(activity.price_cents for activity in day.activities)
        if day.daily_cost_cents != activity_cost + day.meals.total_cost_cents + day.local_transport_cents:
            raise ValueError("Daily costs do not add up")
        if sum(item.cost_cents for item in day.schedule) != day.daily_cost_cents:
            raise ValueError("Schedule costs do not add up")
        scheduled = [item for item in day.schedule if item.kind == "activity"]
        if [item.activity_id for item in scheduled] != ids:
            raise ValueError("Schedule and activity IDs differ")
        for item, activity in zip(scheduled, day.activities, strict=True):
            if (minutes(item.end) - minutes(item.start) != activity.duration_minutes
                    or item.cost_cents != activity.price_cents):
                raise ValueError("Activity duration or price changed")
        last_end = 0
        for item in day.schedule:
            start, end = minutes(item.start), minutes(item.end)
            if start < last_end or end <= start:
                raise ValueError("Schedule overlaps or has invalid duration")
            last_end = end
        if day.date == trip.start_date and minutes(day.schedule[0].start) < minutes(flight.outbound_arrival):
            raise ValueError("Schedule starts before arrival")
        if day.date == trip.end_date and last_end > minutes(flight.return_departure) - 60:
            raise ValueError("Schedule does not leave airport check-in time")
        activity_total += activity_cost
        food_total += day.meals.total_cost_cents
        transport_total += day.local_transport_cents
    expected = {
        "round_trip_flights_cents": flight.total_price_cents,
        "lodging_cents": lodging.total_price_cents,
        "activities_cents": activity_total,
        "food_cents": food_total,
        "local_transport_cents": transport_total,
    }
    if costs.model_dump() != expected or plan.total_cost_cents != sum(expected.values()):
        raise ValueError("Cost breakdown does not add up")
    if plan.budget_cents != trip.budget_cents or sum(expected.values()) > trip.budget_cents:
        raise ValueError("Budget exceeded or changed")
    if plan.remaining_cents != trip.budget_cents - sum(expected.values()):
        raise ValueError("Remaining amount is wrong")


def validate_final(candidate: PlanResult, assembled: PlanResult | None, trip: TripRequest) -> None:
    if candidate.status == "success":
        if assembled is None:
            raise ValueError("Call assemble_itinerary successfully before returning success")
        validate_plan(candidate, trip)
        if candidate != assembled:
            raise ValueError("Copy the complete last successful assemble_itinerary result unchanged")
    elif (candidate.destination, candidate.start_date, candidate.end_date,
          candidate.currency, candidate.travelers, candidate.budget_cents) != (
        trip.destination, trip.start_date, trip.end_date, trip.currency, trip.travelers, trip.budget_cents
    ):
        raise ValueError("Terminal response must retain requested trip metadata")

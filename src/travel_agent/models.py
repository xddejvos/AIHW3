"""Input, tool arguments, and strict structured output contracts."""

from datetime import date, timedelta
from decimal import Decimal
import re
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_TRIP_DAYS = 7
PACE_LIMITS = {"relaxed": 1, "balanced": 2, "intensive": 3}
Pace = Literal["relaxed", "balanced", "intensive"]
Money = Annotated[int, Field(ge=0)]
Nonempty = Annotated[str, Field(min_length=1, max_length=120)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Preferences(StrictModel):
    pace: Pace = "balanced"
    interests: list[Nonempty] = Field(default_factory=list, max_length=10)
    dietary: list[Nonempty] = Field(default_factory=list, max_length=10)


class TripRequest(StrictModel):
    destination: Nonempty
    start_date: date
    end_date: date
    budget: Decimal
    currency: Nonempty = "EUR"
    origin: Nonempty = "Prague"
    travelers: Annotated[int, Field(ge=1, le=8)] = 1
    preferences: Preferences = Field(default_factory=Preferences)
    preferred_area: Literal["center", "outer"] = "center"
    lodging_max_total: Decimal | None = None

    @field_validator("destination", "origin", "currency")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Must not be blank")
        return value.strip()

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def iso_date(cls, value: object) -> date:
        if type(value) is date:
            return value
        if isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
            return date.fromisoformat(value)
        raise ValueError("Use an ISO date: YYYY-MM-DD")

    @field_validator("budget", "lodging_max_total", mode="before")
    @classmethod
    def money(cls, value: object) -> Decimal | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise ValueError("Use a JSON number, not text")
        amount = Decimal(str(value))
        if not amount.is_finite() or amount <= 0 or amount > 1_000_000:
            raise ValueError("Amount must be positive and at most 1000000 EUR")
        if amount != amount.quantize(Decimal("0.01")):
            raise ValueError("Use at most two decimal places")
        return amount

    @model_validator(mode="after")
    def date_order(self) -> Self:
        day_count = (self.end_date - self.start_date).days + 1
        if not 1 <= day_count <= MAX_TRIP_DAYS:
            raise ValueError(f"Trip must last 1 to {MAX_TRIP_DAYS} inclusive days")
        return self

    @property
    def dates(self) -> list[date]:
        return [self.start_date + timedelta(days=i)
                for i in range((self.end_date - self.start_date).days + 1)]

    @property
    def budget_cents(self) -> int:
        return int(self.budget * 100)


class WeatherArgs(StrictModel):
    destination: Nonempty
    dates: list[date]


class FlightArgs(StrictModel):
    origin: Nonempty
    destination: Nonempty
    start_date: date
    end_date: date
    travelers: int


class LodgingArgs(StrictModel):
    destination: Nonempty
    start_date: date
    end_date: date
    travelers: int
    area: Literal["center", "outer"]
    max_total_price: Money = Field(description="Total EUR cents for all nights and travelers")


class AttractionArgs(StrictModel):
    destination: Nonempty
    dates: list[date]
    interests: list[str]
    pace: Pace


class DaySelection(StrictModel):
    date: date
    activity_ids: list[str]


class AssembleArgs(StrictModel):
    flight_id: str
    lodging_id: str
    days: list[DaySelection]


class Weather(StrictModel):
    date: date
    condition: str
    temperature_c: int
    source: Literal["mock"]


class Flight(StrictModel):
    id: str
    origin: str
    destination: str
    departure_date: date
    return_date: date
    outbound_departure: str
    outbound_arrival: str
    return_departure: str
    return_arrival: str
    travelers: int
    currency: Literal["EUR"]
    total_price_cents: Money
    source: Literal["mock"]


class Lodging(StrictModel):
    id: str
    name: str
    destination: str
    area: Literal["center", "outer"]
    check_in: date
    check_out: date
    nights: int
    travelers: int
    nightly_price_cents: Money
    total_price_cents: Money
    currency: Literal["EUR"]
    source: Literal["mock"]


class Activity(StrictModel):
    id: str
    name: str
    tags: list[str]
    price_cents: Money
    open_weekdays: list[int]
    duration_minutes: int
    indoor: bool
    currency: Literal["EUR"]
    source: Literal["mock"]


class ScheduleItem(StrictModel):
    start: str
    end: str
    kind: Literal["activity", "meal", "transport"]
    title: str
    activity_id: str | None
    cost_cents: Money


class Meals(StrictModel):
    dietary: list[str]
    description: str
    total_cost_cents: Money


class DayPlan(StrictModel):
    date: date
    weather: Weather
    schedule: list[ScheduleItem]
    activities: list[Activity]
    meals: Meals
    local_transport_cents: Money
    daily_cost_cents: Money


class CostBreakdown(StrictModel):
    round_trip_flights_cents: Money
    lodging_cents: Money
    activities_cents: Money
    food_cents: Money
    local_transport_cents: Money


class PlanResult(StrictModel):
    status: Literal["success", "needs_clarification", "unable_to_plan"]
    destination: str | None
    start_date: date | None
    end_date: date | None
    currency: str | None
    travelers: int | None
    days: list[DayPlan]
    selected_flight: Flight | None
    selected_lodging: Lodging | None
    costs: CostBreakdown | None
    total_cost_cents: Money | None
    budget_cents: Money | None
    remaining_cents: Money | None
    question: str | None
    reason: str | None
    data_source: Literal["mock"]

    @model_validator(mode="after")
    def status_contract(self) -> Self:
        if self.status == "success":
            required = (self.destination, self.start_date, self.end_date, self.currency,
                        self.travelers, self.selected_flight, self.selected_lodging,
                        self.costs, self.total_cost_cents, self.budget_cents, self.remaining_cents)
            if any(value is None for value in required) or not self.days:
                raise ValueError("Success requires a complete itinerary")
            if self.question is not None or self.reason is not None:
                raise ValueError("Success cannot contain a question or failure reason")
        else:
            if (self.days or self.selected_flight is not None or self.selected_lodging is not None
                    or self.costs is not None or self.total_cost_cents is not None
                    or self.remaining_cents is not None):
                raise ValueError("Unsuccessful output cannot contain an unverified plan")
            message = self.question if self.status == "needs_clarification" else self.reason
            if not message or not message.strip():
                raise ValueError("A question or reason is required")
            if self.status == "needs_clarification" and (self.reason is not None or message.count("?") != 1):
                raise ValueError("Provide exactly one question and no reason")
            if self.status == "unable_to_plan" and self.question is not None:
                raise ValueError("Failure requires a reason, not a question")
        return self

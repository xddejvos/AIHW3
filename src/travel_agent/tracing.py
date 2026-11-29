"""Append-only observable events. Never record model reasoning or credentials."""

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO


def redact(value: object) -> object:
    if isinstance(value, dict):
        return {key: "[REDACTED]" if str(key).lower() in {"api_key", "openai_api_key", "authorization"}
                else redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, str):
        secret = os.getenv("OPENAI_API_KEY")
        if secret:
            value = value.replace(secret, "[REDACTED]")
        return re.sub(r"\bsk-[A-Za-z0-9_-]{8,}", "[REDACTED]", value)
    return value


class Trace:
    def __init__(self, path: Path | None = None):
        self.sequence = 0
        self.stream: TextIO | None = None
        self.events: list[dict] = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.stream = path.open("x", encoding="utf-8")

    def emit(self, event: str, **data: object) -> None:
        self.sequence += 1
        record = {"sequence": self.sequence, "time": datetime.now(timezone.utc).isoformat(),
                  "event": event, **data}
        safe = redact(record)
        self.events.append(safe)
        if self.stream:
            self.stream.write(json.dumps(safe, ensure_ascii=False, default=str) + "\n")
            self.stream.flush()

    def close(self) -> None:
        if self.stream:
            self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

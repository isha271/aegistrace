"""State persistence backends for AegisTrace (Upstash Redis REST or local JSON)."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any, Protocol


class StateStore(Protocol):
    """Persistence protocol for shared audit ledger, telemetry, and custom documents."""

    @property
    def mode(self) -> str: ...

    def get_json(self, key: str, default: Any) -> Any: ...

    def set_json(self, key: str, value: Any) -> None: ...


class MemoryStateStore:
    """In-process ephemeral store for isolated unit tests and CI."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}

    @property
    def mode(self) -> str:
        return "in_memory"

    def get_json(self, key: str, default: Any) -> Any:
        return self._data.get(key, default)

    def set_json(self, key: str, value: Any) -> None:
        self._data[key] = value


class LocalFileStateStore:
    """File-backed store for Docker/Uvicorn and warm serverless instances."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def mode(self) -> str:
        return "local_file"

    def _read_all(self) -> dict[str, Any]:
        if not self._path.exists():
            return {}
        try:
            return json.loads(self._path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def get_json(self, key: str, default: Any) -> Any:
        return self._read_all().get(key, default)

    def set_json(self, key: str, value: Any) -> None:
        data = self._read_all()
        data[key] = value
        self._path.write_text(json.dumps(data), encoding="utf-8")


class UpstashRedisStateStore:
    """Zero-dependency Upstash Redis REST store for multi-container Vercel persistence."""

    def __init__(self, rest_url: str, rest_token: str, prefix: str = "aegistrace:") -> None:
        self._url = rest_url.rstrip("/")
        self._token = rest_token
        self._prefix = prefix

    @property
    def mode(self) -> str:
        return "upstash_redis"

    def _cmd(self, payload: list[str]) -> Any:
        req = urllib.request.Request(
            url=self._url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            return json.loads(resp.read().decode("utf-8")).get("result")

    def get_json(self, key: str, default: Any) -> Any:
        try:
            raw = self._cmd(["GET", f"{self._prefix}{key}"])
            return json.loads(raw) if raw else default
        except Exception:
            return default

    def set_json(self, key: str, value: Any) -> None:
        try:
            self._cmd(["SET", f"{self._prefix}{key}", json.dumps(value)])
        except Exception:
            pass


def build_default_store() -> StateStore:
    """Select Upstash Redis if configured, otherwise /tmp file store on Vercel or local."""
    url = os.getenv("UPSTASH_REDIS_REST_URL", "").strip()
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
    if url and token:
        return UpstashRedisStateStore(url, token)
    if os.getenv("VERCEL", ""):
        return LocalFileStateStore(Path("/tmp/aegistrace_state.json"))
    return MemoryStateStore()

"""HTTP client for the DefiLlama API."""

from __future__ import annotations

import json
import math
import re
import sys
import time
from calendar import monthrange
from datetime import datetime, timezone
from typing import Any, Dict, Mapping, Optional, Literal, TypedDict

import requests

from .errors import ApiError, ApiKeyRequiredError, NotFoundError, RateLimitError


class DefiLlamaConfig(TypedDict, total=False):
    api_key: str
    apiKey: str
    timeout: int


BaseUrl = Literal["main", "v2", "bridges", "coins", "stablecoins"]

BASE_URLS: Dict[str, str] = {
    "main": "https://api.llama.fi",
    "v2": "https://api.llama.fi/v2",
    "pro": "https://pro-api.llama.fi",
    "bridges": "https://bridges.llama.fi",
    "coins": "https://coins.llama.fi",
    "stablecoins": "https://stablecoins.llama.fi",
}


# HTTP dates use English names regardless of the host locale.
_WEEKDAYS = "Mon Tue Wed Thu Fri Sat Sun".split()
_SHORT_DAY = f"(?:{'|'.join(_WEEKDAYS)})"
_MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
_MONTH = f"(?:{'|'.join(_MONTHS)})"
_TIME = r"\d{2}:\d{2}:\d{2}"
_HTTP_DATE = re.compile(
    rf"{_SHORT_DAY}, \d\d {_MONTH} \d{{4}} {_TIME} GMT"
    r"|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), "
    rf"\d\d-{_MONTH}-\d\d {_TIME} GMT"
    rf"|{_SHORT_DAY} {_MONTH} [ \d]\d {_TIME} \d{{4}}"
)


def _parse_retry_after(value: Optional[str]) -> Optional[int]:
    if not value or not value.isascii():
        return None
    value = value.strip(" \t")
    if value.isdigit():
        digits = value.lstrip("0") or "0"
        if len(digits) > len(str(sys.maxsize)):
            return None
        seconds = int(digits)
        return seconds if seconds <= sys.maxsize else None
    if not _HTTP_DATE.fullmatch(value):
        return None
    if value.endswith(" GMT"):
        _, day, month, year_text, clock, _ = value.replace("-", " ").split()
    else:
        _, month, day, clock, year_text = value.split()
    try:
        now = math.floor(time.time())
        fields = (_MONTHS.index(month) + 1, int(day), *map(int, clock.split(":")))
        year = int(year_text)
        if len(year_text) == 2:
            # Resolve the RFC 850 century before validating leap days.
            current = time.gmtime(now)
            cutoff = current.tm_year + 50
            year += (cutoff // 100) * 100
            if (year, *fields) > (cutoff, *current[1:6]):
                year -= 100
        # Check month-end leap-second syntax only, without a historical leap-second table.
        leap_second = clock == "23:59:60"
        if leap_second:
            if fields[1] != monthrange(year, fields[0])[1]:
                return None
            fields = (*fields[:-1], 59)
        deadline = datetime(year, *fields, tzinfo=timezone.utc)
        if value[:3] != _WEEKDAYS[deadline.weekday()]:
            return None
        return max(0, int(deadline.timestamp()) + leap_second - now)
    except (ValueError, OverflowError, OSError):
        return None


class BaseClient:
    """Low-level HTTP client used by all modules."""

    def __init__(self, config: Optional[Mapping[str, Any]] = None) -> None:
        config = config or {}
        api_key = None
        if "api_key" in config:
            api_key = config.get("api_key")
        elif "apiKey" in config:
            api_key = config.get("apiKey")
        self._api_key = api_key
        timeout_ms = config.get("timeout", 30000)
        self._timeout = timeout_ms / 1000.0

    @property
    def has_api_key(self) -> bool:
        """Return True when a Pro API key is configured."""

        return bool(self._api_key)

    @property
    def timeout(self) -> float:
        """Return the configured request timeout in seconds."""

        return self._timeout

    def get_api_key(self) -> Optional[str]:
        """Return the configured API key, if any."""

        return self._api_key

    def _build_url(
        self,
        endpoint: str,
        requires_auth: bool,
        base: BaseUrl = "main",
        api_namespace: str = "api",
    ) -> str:
        if base == "v2":
            if not self._api_key:
                raise ApiKeyRequiredError(endpoint)
            return f"{BASE_URLS['pro']}/{self._api_key}/api/v2{endpoint}"
        if base == "bridges":
            if not self._api_key:
                raise ApiKeyRequiredError(endpoint)
            return f"{BASE_URLS['pro']}/{self._api_key}/bridges{endpoint}"
        if base == "coins":
            return f"{BASE_URLS['coins']}{endpoint}"
        if base == "stablecoins":
            return f"{BASE_URLS['stablecoins']}{endpoint}"
        if requires_auth:
            if not self._api_key:
                raise ApiKeyRequiredError(endpoint)
            namespace = f"/{api_namespace}" if api_namespace else ""
            return f"{BASE_URLS['pro']}/{self._api_key}{namespace}{endpoint}"
        return f"{BASE_URLS['main']}{endpoint}"

    def _handle_response(self, response: requests.Response, endpoint: str) -> Any:
        if response.ok:
            return response.json()
        if response.status_code == 404:
            raise NotFoundError(endpoint)
        if response.status_code == 429:
            raise RateLimitError(_parse_retry_after(response.headers.get("Retry-After")))
        try:
            error_body = response.json()
        except (ValueError, RecursionError) as exc:
            if isinstance(exc, UnicodeError) or (
                isinstance(exc, ValueError) and "\0" in (response.encoding or "")
            ):
                text = response.content.decode("utf-8", errors="replace")
                try:
                    error_body = json.loads(text)
                except (ValueError, RecursionError):
                    error_body = text
            else:
                try:
                    error_body = response.text
                except (ValueError, RecursionError):
                    error_body = response.content.decode("utf-8", errors="replace")
        # A usage response can echo the key-bearing URL in its reason.
        reason = response.status_code if endpoint == "/usage" else response.reason
        raise ApiError(
            response.status_code,
            f"API request failed: {reason}",
            error_body,
        )

    def _filter_params(self, params: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
        if not params:
            return None
        filtered: Dict[str, Any] = {}
        for key, value in params.items():
            if value is not None:
                filtered[key] = value
        return filtered or None

    def get(
        self,
        endpoint: str,
        *,
        params: Optional[Mapping[str, Any]] = None,
        requires_auth: bool = False,
        base: BaseUrl = "main",
        api_namespace: str = "api",
    ) -> Any:
        """Perform a GET request and return parsed JSON."""

        url = self._build_url(endpoint, requires_auth, base, api_namespace)
        response = requests.get(
            url,
            params=self._filter_params(params),
            timeout=self._timeout,
            headers={"Accept": "application/json"},
        )
        return self._handle_response(response, endpoint)

    def post(
        self,
        endpoint: str,
        body: Any,
        *,
        requires_auth: bool = False,
        base: BaseUrl = "main",
        api_namespace: str = "api",
    ) -> Any:
        """Perform a POST request and return parsed JSON."""

        url = self._build_url(endpoint, requires_auth, base, api_namespace)
        response = requests.post(
            url,
            json=body,
            timeout=self._timeout,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        return self._handle_response(response, endpoint)

"""USGS Water Data APIs (``api.waterdata.usgs.gov``; the USGS snow stations).

No account is needed. A free API key, read from ``API_USGS_PAT`` (the variable
USGS's own ``dataretrieval`` package reads), only raises the rate limits; it is
sent as the ``X-Api-Key`` header.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any

from easysnowdata.auth._base import Detection, Provider

__all__ = ["USGSProvider"]


class USGSProvider(Provider):
    name = "usgs"
    title = "USGS Water Data APIs"
    optional = True
    env_vars = ("API_USGS_PAT",)
    signup_url = "https://api.waterdata.usgs.gov/signup/"
    setup_instructions = """\
The USGS Water Data APIs need no account. To raise the anonymous rate limits,
request a free API key at https://api.waterdata.usgs.gov/signup/ and set
API_USGS_PAT."""

    def detect(self) -> Detection:
        if os.environ.get("API_USGS_PAT", "").strip():
            return Detection(True, "env:API_USGS_PAT")
        return Detection(True, "anonymous")

    def ensure(self, **kwargs: Any) -> str | None:
        """Return the API key, or ``None`` to run anonymously."""
        key = os.environ.get("API_USGS_PAT", "").strip() or None
        self._ensured = key
        return key

    def headers(self) -> dict[str, str]:
        """``{"X-Api-Key": key}``, or nothing without a key."""
        key = self.ensure()
        return {"X-Api-Key": key} if key else {}

    @contextlib.contextmanager
    def env(self) -> Iterator[dict[str, Any]]:
        yield {"headers": self.headers()}

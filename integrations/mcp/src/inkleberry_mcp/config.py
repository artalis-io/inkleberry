"""Operator-owned route and resource configuration."""

import ipaddress
import re
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Endpoint(StrictModel):
    base_url: str = Field(max_length=2048)
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    allow_anonymous: bool = False
    concurrency: int = Field(default=2, ge=1, le=32)

    @model_validator(mode="after")
    def check_endpoint(self):
        if any(c.isspace() or ord(c) < 32 or c == "\\" for c in self.base_url):
            raise ValueError("invalid endpoint URL")
        url = urlsplit(self.base_url)
        if not url.hostname or url.username is not None or url.query or url.fragment:
            raise ValueError("endpoint must be a base URL without userinfo, query or fragment")
        if url.port is not None and not 1 <= url.port <= 65535:
            raise ValueError("invalid endpoint port")
        try:
            loopback = ipaddress.ip_address(url.hostname).is_loopback
        except ValueError:
            loopback = False
        if url.scheme != "https" and not (url.scheme == "http" and loopback):
            raise ValueError("endpoint requires HTTPS or an explicit loopback IP")
        if self.allow_anonymous:
            if not loopback or self.api_key_env:
                raise ValueError("anonymous routes require loopback and no key")
        elif not self.api_key_env:
            raise ValueError("authenticated routes require api_key_env")
        return self

    @property
    def completion_url(self):
        return self.base_url.rstrip("/") + "/chat/completions"


class ModelRoute(StrictModel):
    endpoint: str
    upstream_model: str = Field(min_length=1, max_length=256)
    description: str = Field(default="", max_length=256)


class Settings(StrictModel):
    default_model: str
    models: dict[str, ModelRoute] = Field(min_length=1, max_length=32)
    endpoints: dict[str, Endpoint] = Field(min_length=1, max_length=32)
    max_input_bytes: int = Field(default=65536, ge=1, le=262144)
    max_output_bytes: int = Field(default=16384, ge=1, le=65536)
    max_output_tokens: int = Field(default=2048, ge=1, le=8192)
    max_timeout_ms: int = Field(default=60000, ge=1, le=600000)
    max_inflight: int = Field(default=4, ge=1, le=64)

    @field_validator("models", "endpoints")
    @classmethod
    def check_names(cls, entries):
        if any(not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}", name) for name in entries):
            raise ValueError("use simple route and endpoint aliases")
        return entries

    @model_validator(mode="after")
    def check_routes(self):
        if self.default_model not in self.models:
            raise ValueError("default model must be configured")
        if any(route.endpoint not in self.endpoints for route in self.models.values()):
            raise ValueError("model references an unknown endpoint")
        return self


def load_settings(path: Path) -> Settings:
    with path.open("rb") as file:
        raw = file.read(65537)
    if len(raw) > 65536:
        raise ValueError("configuration exceeds size limit")
    return Settings.model_validate(tomllib.loads(raw.decode("utf-8")))

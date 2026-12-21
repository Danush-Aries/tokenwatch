"""Transparent proxy router for Anthropic and OpenAI chat endpoints.

Request bodies are passed to the configured upstream, the ``usage`` block
is parsed from the response, cost is computed, and a row is recorded to SQLite.
Responses are buffered and decoded by HTTPX. Only JSON usage is accounted for.
"""

from __future__ import annotations

import os
import time

import httpx
from fastapi import APIRouter, Request, Response

from . import store
from .pricing import cost_usd

router = APIRouter()

# Headers we must not forward: they describe the hop to tokenwatch, not upstream.
_HOP_BY_HOP = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "accept-encoding",
    "proxy-authorization",
    "proxy-authenticate",
    "te",
    "trailer",
    "upgrade",
    "cookie",
    "set-cookie",
}


def _upstream_anthropic() -> str:
    return os.environ.get(
        "TOKENWATCH_UPSTREAM_ANTHROPIC", "https://api.anthropic.com"
    ).rstrip("/")


def _upstream_openai() -> str:
    return os.environ.get(
        "TOKENWATCH_UPSTREAM_OPENAI", "https://api.openai.com"
    ).rstrip("/")


def _forward_headers(request: Request) -> dict[str, str]:
    """Copy client headers, dropping hop-by-hop ones so auth passes through."""
    return {
        k: v for k, v in request.headers.items() if k.lower() not in _HOP_BY_HOP
    }


async def _proxy(request: Request, base_url: str, path: str, flavor: str) -> Response:
    body = await request.body()
    headers = _forward_headers(request)
    url = httpx.URL(f"{base_url}{path}").copy_with(query=request.scope["query_string"] or None)

    started = time.perf_counter()
    status = 0
    upstream_body = b""
    upstream_headers: dict[str, str] = {}
    media_type = "application/json"
    payload: dict = {}

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            resp = await client.request(
                request.method, url, content=body, headers=headers
            )
        status = resp.status_code
        upstream_body = resp.content
        media_type = resp.headers.get("content-type", "application/json")
        # Preserve everything except hop-by-hop/length headers we cannot honor.
        upstream_headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in _HOP_BY_HOP | {"content-type", "content-encoding"}
        }
        try:
            data = resp.json()
            if isinstance(data, dict):
                payload = data
        except (ValueError, RecursionError):
            payload = {}
    except httpx.HTTPError:
        status = 502
        payload = {"error": {"type": "upstream_error", "message": "Provider request failed"}}
        import json

        upstream_body = json.dumps(payload).encode()

    latency_ms = (time.perf_counter() - started) * 1000.0

    _record(payload, flavor, request, latency_ms, status)

    return Response(
        content=upstream_body,
        status_code=status,
        headers=upstream_headers,
        media_type=media_type,
    )


def _record(
    payload: dict, flavor: str, request: Request, latency_ms: float, status: int
) -> None:
    """Extract usage + model from a response payload and persist a row."""
    payload = payload if isinstance(payload, dict) else {}
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    def count(key: str) -> int:
        # Ignore malformed values and prevent integer overflow on SQLite insert.
        value = usage.get(key)
        if isinstance(value, str) and value.isascii() and value.isdigit() and len(value) <= 10:
            value = int(value)
        return value if type(value) is int and 0 <= value <= 10**10 else 0

    if flavor == "anthropic":
        prompt, completion = count("input_tokens"), count("output_tokens")
    else:
        prompt, completion = count("prompt_tokens"), count("completion_tokens")

    model = payload.get("model")
    if not isinstance(model, str) or not model:
        model = "unknown"
    # JSON can contain unpaired surrogates that SQLite cannot store as UTF-8.
    try:
        model.encode("utf-8")
    except UnicodeEncodeError:
        model = "unknown"
    cost = cost_usd(model, prompt, completion)

    store.record(
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        cost_usd=cost,
        latency_ms=latency_ms,
        status=status,
    )


@router.post("/v1/messages")
async def messages(request: Request) -> Response:
    """Anthropic-shaped proxy endpoint."""
    return await _proxy(request, _upstream_anthropic(), "/v1/messages", "anthropic")


@router.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    """OpenAI-shaped proxy endpoint."""
    return await _proxy(
        request, _upstream_openai(), "/v1/chat/completions", "openai"
    )

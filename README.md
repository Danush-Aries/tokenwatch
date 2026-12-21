# tokenwatch

A self-hosted LLM cost dashboard. tokenwatch is a **transparent proxy** that sits
between your app and the Anthropic / OpenAI APIs: it passes through request bodies and query parameters, reads the `usage` block from the response, prices it against an
editable rate card, and shows you the running spend on a live dashboard.

Use non-streaming requests for cost tracking. The proxy buffers responses,
so event streams are delivered together and SSE usage is not counted. Costs
are estimates based on input and output tokens. Cached token discounts and
provider-specific surcharges are outside this calculation.

### Deployment boundary

The dashboard and usage API have no login. Host and Docker Compose defaults
are loopback only. For shared access put the service behind authentication
and TLS. The proxy forwards provider credentials to the configured upstream.
Use only trusted endpoints. Browser cookies and proxy authentication are
excluded. No third-party scripts are needed for the dashboard.

## Features

- **Drop-in proxy** for `/v1/messages` (Anthropic) and `/v1/chat/completions` (OpenAI)
- **Live pricing** from `backend/app/pricing.yaml` (USD per 1M tokens, reloaded per request)
- **SQLite storage** — zero external services
- **Dashboard** at `/`: total spend, per-model table, per-day chart, recent requests (auto-refresh 10s)
- **JSON API** at `/api/usage`
- **One-command Docker** deploy

## Quick start

### With uv

```bash
uv run tokenwatch          # serves on http://localhost:8000
```

### With Docker

```bash
docker compose up          # serves on http://localhost:8000
```

Open http://localhost:8000 for the dashboard.

## Point your SDK at tokenwatch

Set the client `base_url` to your tokenwatch host. Auth headers are passed
through to the real upstream unchanged.

**Anthropic (Python)**

```python
from anthropic import Anthropic

client = Anthropic(base_url="http://localhost:8000", api_key="sk-ant-...")
client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=256,
    messages=[{"role": "user", "content": "hello"}],
)
```

**OpenAI (Python)**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="sk-...")
client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "hello"}],
)
```

Every call now shows up on the dashboard with its computed cost.

## Configuration

All via environment variables:

| Variable                       | Default                     | Purpose                                  |
| ------------------------------ | --------------------------- | ---------------------------------------- |
| `TOKENWATCH_UPSTREAM_ANTHROPIC`| `https://api.anthropic.com` | Anthropic upstream base URL              |
| `TOKENWATCH_UPSTREAM_OPENAI`   | `https://api.openai.com`    | OpenAI upstream base URL                 |
| `TOKENWATCH_DB`                | `tokenwatch.db`             | SQLite database path                     |
| `TOKENWATCH_HOST`              | `127.0.0.1`                   | Bind host                                |
| `TOKENWATCH_PORT`              | `8000`                      | Bind port                                |

### Pricing

Edit `backend/app/pricing.yaml` — prices are USD per 1,000,000 tokens. With
`uv run tokenwatch`, changes take effect on the next request. Docker installs
a copy of the file, so run `docker compose up --build` after editing it.
Unknown models fall back to the `_default` entry.

## Development

```bash
uv run --extra dev pytest -o addopts= -ra
```

## License

MIT © 2026 Dhanush Shankar

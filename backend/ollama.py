"""Streaming model downloads through the configured Ollama server."""
from __future__ import annotations

import json
import logging

import httpx
from fastapi.responses import StreamingResponse

from backend.workspaces import WorkspaceError

logger = logging.getLogger(__name__)


def _line(data: dict) -> bytes:
    return (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8")


class PullResponse(StreamingResponse):
    def __init__(self, content, cleanup, **kwargs):
        super().__init__(content, **kwargs)
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.cleanup()


async def pull_model(base_url: str, model: str, on_success=None) -> StreamingResponse:
    client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=3.0))
    response = None
    closed = False

    async def cleanup():
        nonlocal closed
        if closed:
            return
        closed = True
        try:
            if response is not None:
                await response.aclose()
        finally:
            await client.aclose()

    try:
        request = client.build_request(
            "POST",
            f"{base_url.rstrip('/')}/api/pull",
            json={"model": model, "stream": True},
        )
        response = await client.send(request, stream=True)
        if response.status_code >= 400:
            await response.aread()
            detail = f"Ollama rejected the download (HTTP {response.status_code})."
            try:
                payload = response.json()
                if isinstance(payload, dict) and isinstance(payload.get("error"), str):
                    detail = payload["error"]
            except ValueError:
                pass
            raise WorkspaceError(502, detail)
    except WorkspaceError:
        await cleanup()
        raise
    except httpx.HTTPError:
        await cleanup()
        raise WorkspaceError(
            503, "Local Ollama is unavailable. Start Ollama and try downloading the model again."
        ) from None
    except BaseException:
        await cleanup()
        raise

    async def events():
        success = False
        try:
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    yield _line({"error": "Ollama returned invalid download progress."})
                    return
                if not isinstance(event, dict):
                    yield _line({"error": "Ollama returned invalid download progress."})
                    return
                if event.get("error"):
                    yield _line({"error": str(event["error"])})
                    return
                output = {"model": model, "status": str(event.get("status", ""))}
                for key in ("digest",):
                    if isinstance(event.get(key), str):
                        output[key] = event[key]
                for key in ("total", "completed"):
                    if isinstance(event.get(key), (int, float)):
                        output[key] = event[key]
                if output["status"] == "success":
                    success = True
                    output["done"] = True
                yield _line(output)
                if success:
                    if on_success is not None:
                        on_success()
                    return
            if not success:
                yield _line({"error": "Ollama ended the download before reporting success."})
        except httpx.HTTPError:
            yield _line({"error": "The connection to Ollama was lost during the download."})
        finally:
            await cleanup()

    return PullResponse(
        events(),
        cleanup,
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )

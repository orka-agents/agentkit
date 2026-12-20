"""Chat Completions ``stream: true`` behavior that needs a scripted runtime.

The shared conformance suite covers the wire format against every real adapter.
These tests use a fake runtime to reach paths an offline model double cannot:
a client that disconnects mid-run, and a fatal run failure on a streaming
request.
"""

from __future__ import annotations

import asyncio
import json
from types import TracebackType

from fastapi.testclient import TestClient

from agentkit_serve_common.config import AgentSpec
from agentkit_serve_common.conversation import RunRequest
from agentkit_serve_common.runtime import AgentRunError, RunResult, RuntimeSession
from agentkit_serve_common.server import create_app


def _spec() -> AgentSpec:
    return AgentSpec.model_validate({
        "abiVersion": "v0",
        "metadata": {"name": "stream-test"},
        "model": {"provider": "openai-compatible", "baseURL": "https://api.openai.com/v1", "name": "gpt-4o-mini"},
        "instructions": "hi",
        "tools": [],
        "expose": {"openai": True, "port": 8080},
    })


class _Runtime:
    """Answers each run; optionally blocks the first run until it is cancelled."""

    def __init__(self, error: AgentRunError | None = None, block_first: bool = False):
        self.error = error
        self.block_first = block_first
        self.started = asyncio.Event()
        self.cancelled = False
        self.runs = 0

    async def __aenter__(self) -> RuntimeSession:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        return None

    async def run(self, request: RunRequest) -> RunResult:
        self.runs += 1
        if self.error is not None:
            raise self.error
        if self.block_first and self.runs == 1:
            self.started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return RunResult(text=f"answer {self.runs}", usage={"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5})


class _Factory:
    def __init__(self, runtime: _Runtime):
        self.runtime = runtime

    def build_runtime(self, spec: AgentSpec) -> RuntimeSession:
        return self.runtime


_BODY = json.dumps({"messages": [{"role": "user", "content": "hello"}], "stream": True}).encode()


async def _post(app, receive) -> list[dict]:
    """Drive one raw ASGI ``POST /v1/chat/completions`` and collect what is sent."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(_BODY)).encode())],
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8080),
        "root_path": "",
        "app": app,
    }
    sent: list[dict] = []

    async def send(message: dict) -> None:
        sent.append(message)

    await app(scope, receive, send)
    return sent


def _receive(body: bytes, disconnect_after: asyncio.Event):
    """ASGI receive: the request body, then a disconnect once the event is set."""
    pending = [{"type": "http.request", "body": body, "more_body": False}]

    async def receive() -> dict:
        if pending:
            return pending.pop()
        await disconnect_after.wait()
        return {"type": "http.disconnect"}

    return receive


def test_client_disconnect_cancels_the_run_and_the_next_request_works():
    runtime = _Runtime(block_first=True)
    app = create_app(_spec(), _Factory(runtime))

    async def scenario():
        async with app.router.lifespan_context(app):
            # The client goes away while the first run is still in progress.
            first = await asyncio.wait_for(_post(app, _receive(_BODY, runtime.started)), timeout=5)
            # The second client stays connected until its response is complete.
            done = asyncio.Event()
            second = await asyncio.wait_for(_post(app, _receive(_BODY, done)), timeout=5)
            done.set()
            return first, second

    first, second = asyncio.run(scenario())

    assert runtime.cancelled
    assert first[0]["status"] == 499
    assert not any(b"data:" in m.get("body", b"") for m in first)

    assert second[0]["status"] == 200
    body = b"".join(m.get("body", b"") for m in second).decode()
    assert '"content":"answer 2"' in body
    assert body.endswith("data: [DONE]\n\n")


def test_fatal_streaming_failure_marks_runtime_unhealthy():
    runtime = _Runtime(error=AgentRunError("tool server exited", status=503, code="ToolServerExited", fatal=True))
    with TestClient(create_app(_spec(), _Factory(runtime))) as client:
        r = client.post("/v1/chat/completions", content=_BODY, headers={"content-type": "application/json"})
        healthz = client.get("/healthz")

    assert r.status_code == 503
    assert r.json() == {"error": {"message": "tool server exited", "type": "agent_error", "code": "ToolServerExited"}}
    assert healthz.status_code == 503


def test_stream_usage_chunk_reports_runtime_usage():
    runtime = _Runtime()
    with TestClient(create_app(_spec(), _Factory(runtime))) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hello"}], "stream": True,
                  "stream_options": {"include_usage": True}},
        )

    events = [block[len("data: "):] for block in r.text.split("\n\n")[:-1]]
    assert events[-1] == "[DONE]"
    usage_chunk = json.loads(events[-2])
    assert usage_chunk["choices"] == []
    assert usage_chunk["model"] == "gpt-4o-mini"
    assert usage_chunk["usage"] == {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}

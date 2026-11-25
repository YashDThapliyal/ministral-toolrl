"""Minimal OpenAI-compatible chat-completions server for testing the BFCL wiring offline.

Usage: uv run python scripts/fake_openai_server.py --port 8765
Answers every request with one tool call to the first offered tool, filling each required
string parameter with "x" (or a plain text answer when no tools are offered). It exists only to
exercise BFCL's generate and evaluate steps on a machine without vLLM; its scores mean nothing.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def fake_completion(request: dict[str, Any]) -> dict[str, Any]:
    """Build a chat.completion response for a request."""
    tools = request.get("tools") or []
    message: dict[str, Any] = {"role": "assistant", "content": None}
    if tools:
        fn = tools[0]["function"]
        props = fn.get("parameters", {}).get("properties", {})
        required = fn.get("parameters", {}).get("required", [])
        args = {k: "x" for k in required if props.get(k, {}).get("type") == "string"}
        message["tool_calls"] = [
            {
                "id": "call00001",
                "type": "function",
                "function": {"name": fn["name"], "arguments": json.dumps(args)},
            }
        ]
        finish = "tool_calls"
    else:
        message["content"] = "No tool is needed."
        finish = "stop"
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "created": 0,
        "model": request.get("model", "fake"),
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


class Handler(BaseHTTPRequestHandler):
    """Routes /v1/models and /v1/chat/completions."""

    fail = False

    def _send(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        self._send({"object": "list", "data": [{"id": "fake", "object": "model"}]})

    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        length = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(length) or b"{}")
        if self.fail:
            self.send_error(400, "fake failure")
            return
        self._send(fake_completion(request))

    def log_message(self, *_: Any) -> None:
        return


def main(argv: list[str] | None = None) -> int:
    """Serve until killed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--fail", action="store_true", help="answer every POST with HTTP 400")
    args = parser.parse_args(argv)
    Handler.fail = args.fail
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

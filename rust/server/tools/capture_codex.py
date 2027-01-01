#!/usr/bin/env python3
"""Capture the exact HTTP requests codex CLI sends to a Responses-API provider.

Logs every request (method, path, headers minus authorization, JSON body) to a
JSONL file and replies with a minimal canned SSE response so the client keeps
going. Used to pin the protocol subset for W16; not part of the real server.

Usage: python3 capture_codex.py [--port 8901] [--log codex_requests.jsonl]
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOG_PATH = "codex_requests.jsonl"
REPLY_TEXT = "Tool loop complete."


def sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def tool_call_response(model: str) -> bytes:
    """First turn: emit an exec_command function call so codex runs a tool loop."""
    rid = f"resp_{int(time.time() * 1000)}"
    args = json.dumps({"cmd": "echo hello-from-tool"})
    item = {
        "id": "fc_0",
        "type": "function_call",
        "status": "completed",
        "call_id": "call_0",
        "name": "exec_command",
        "arguments": args,
    }
    base = {
        "id": rid,
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "model": model,
        "output": [],
        "error": None,
        "incomplete_details": None,
        "usage": None,
    }
    parts = [
        sse("response.created", {"type": "response.created", "response": base}),
        sse(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**item, "status": "in_progress", "arguments": ""},
            },
        ),
        sse(
            "response.function_call_arguments.delta",
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "fc_0",
                "output_index": 0,
                "delta": args,
            },
        ),
        sse(
            "response.function_call_arguments.done",
            {
                "type": "response.function_call_arguments.done",
                "item_id": "fc_0",
                "output_index": 0,
                "arguments": args,
            },
        ),
        sse(
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": 0, "item": item},
        ),
        sse(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    **base,
                    "status": "completed",
                    "output": [item],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            },
        ),
    ]
    return b"".join(parts)


def canned_response(model: str) -> bytes:
    rid = f"resp_{int(time.time() * 1000)}"
    item = {
        "id": "msg_0",
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": REPLY_TEXT, "annotations": []}],
    }
    base = {
        "id": rid,
        "object": "response",
        "created_at": int(time.time()),
        "status": "in_progress",
        "model": model,
        "output": [],
        "error": None,
        "incomplete_details": None,
        "usage": None,
    }
    parts = [
        sse("response.created", {"type": "response.created", "response": base}),
        sse(
            "response.output_item.added",
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {**item, "status": "in_progress", "content": []},
            },
        ),
        sse(
            "response.content_part.added",
            {
                "type": "response.content_part.added",
                "item_id": "msg_0",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            },
        ),
        sse(
            "response.output_text.delta",
            {
                "type": "response.output_text.delta",
                "item_id": "msg_0",
                "output_index": 0,
                "content_index": 0,
                "delta": REPLY_TEXT,
            },
        ),
        sse(
            "response.output_text.done",
            {
                "type": "response.output_text.done",
                "item_id": "msg_0",
                "output_index": 0,
                "content_index": 0,
                "text": REPLY_TEXT,
            },
        ),
        sse(
            "response.content_part.done",
            {
                "type": "response.content_part.done",
                "item_id": "msg_0",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": REPLY_TEXT, "annotations": []},
            },
        ),
        sse(
            "response.output_item.done",
            {"type": "response.output_item.done", "output_index": 0, "item": item},
        ),
        sse(
            "response.completed",
            {
                "type": "response.completed",
                "response": {
                    **base,
                    "status": "completed",
                    "output": [item],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": 1,
                        "total_tokens": 2,
                    },
                },
            },
        ),
    ]
    return b"".join(parts)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[capture] {fmt % args}")

    def _capture(self, body: bytes) -> None:
        headers = {
            k: v for k, v in self.headers.items() if k.lower() != "authorization"
        }
        try:
            parsed = json.loads(body) if body else None
        except json.JSONDecodeError:
            parsed = body.decode(errors="replace")
        record = {
            "ts": time.time(),
            "method": self.command,
            "path": self.path,
            "headers": headers,
            "body": parsed,
        }
        with open(LOG_PATH, "a") as f:
            f.write(json.dumps(record) + "\n")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        self._capture(body)
        if self.path.rstrip("/").endswith("/responses"):
            try:
                req = json.loads(body)
                model = req.get("model", "unknown")
            except (json.JSONDecodeError, AttributeError):
                req, model = {}, "unknown"
            has_tool_output = any(
                isinstance(i, dict) and i.get("type") == "function_call_output"
                for i in req.get("input", [])
            )
            payload = (
                canned_response(model)
                if has_tool_output
                else tool_call_response(model)
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            payload = b'{"error":{"message":"unsupported route","type":"invalid_request_error"}}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    def do_GET(self) -> None:
        self._capture(b"")
        payload = b'{"object":"list","data":[]}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main() -> None:
    global LOG_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8901)
    parser.add_argument("--log", default=LOG_PATH)
    args = parser.parse_args()
    LOG_PATH = args.log
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[capture] listening on 127.0.0.1:{args.port}, logging to {LOG_PATH}")
    server.serve_forever()


if __name__ == "__main__":
    main()

"""The real LangChain OpenAI client, talking to a stub transport instead of OpenAI."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from langchain_openai import ChatOpenAI

from finagent.agents import llm
from finagent.schemas import ClaimList


@pytest.fixture
def stub(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            content = json.dumps({"claims": [{"text": "Revenue was $1.10 billion.", "evidence_ids": ["F1"]}]})
            message = {"role": "assistant", "content": content}
            body = json.dumps({
                "id": "x", "object": "chat.completion", "created": 0, "model": "stub",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()  # fmt: skip
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = ChatOpenAI(model="stub", api_key="test", base_url=f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setattr(llm, "_client", lambda: client)
    yield seen
    server.shutdown()


def test_structured_output_uses_a_strict_schema(stub):
    result = llm.structured(ClaimList, "Write one claim.", "[F1] Revenue was $1.10 billion.")
    assert result.claims[0].evidence_ids == ["F1"]
    schema = stub[0]["response_format"]["json_schema"]
    assert schema["strict"] is True
    assert set(schema["schema"]["$defs"]["Claim"]["required"]) == {"text", "evidence_ids"}
    assert "Never use outside knowledge" in stub[0]["messages"][0]["content"]

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from yt_to_article import agents, llm
from yt_to_article.errors import AppError
from yt_to_article.llm import LocalModel, NoUsableReply


def local_model(*replies, seen=None):
    """A LocalModel whose server is a list of replies, given as text or as (text, finish reason)."""
    queue = list(replies)

    def answer(messages, info):
        if seen is not None:
            seen.append(info)

        reply = queue.pop(0)
        text, reason = reply if isinstance(reply, tuple) else (reply, "stop")
        return ModelResponse(parts=[TextPart(text)], finish_reason=reason)

    model = LocalModel.__new__(LocalModel)
    model.name, model.thinking, model.before_first_call = "fake", True, None
    model.model = FunctionModel(answer, profile={"supports_json_schema_output": True})
    return model


def test_a_typed_reply_and_what_the_agent_was_told():
    seen = []
    reply = local_model('{"starts": [0, 4]}', seen=seen).ask(agents.divider, "text")
    assert reply == agents.Cuts(starts=[0, 4])
    assert "The number of the paragraph where each section starts." in seen[0].instructions


def test_the_language_reaches_the_instructions():
    seen = []
    assert (
        local_model("Texto.", seen=seen).ask(agents.writer, "text", "Brazilian Portuguese")
        == "Texto."
    )
    assert (
        "article in Brazilian Portuguese" in seen[0].instructions
        and "LANGUAGE" not in seen[0].instructions
    )


def test_invalid_json_is_asked_again():
    assert local_model("not json", '{"starts": [3]}').ask(agents.divider, "text").starts == [3]


def test_a_text_that_is_always_cut_is_not_accepted():
    with pytest.raises(NoUsableReply, match="length limit"):
        local_model(("Cut in the", "length"), ("Cut in the", "length")).ask(
            agents.writer, "text", "English"
        )


def test_a_stopped_server_is_a_plain_error(monkeypatch):
    monkeypatch.setattr("yt_to_article.llm.URL", "http://127.0.0.1:9")
    with pytest.raises(AppError, match="Ollama is not running"):
        LocalModel("any")


@pytest.fixture
def ollama_server(monkeypatch, tmp_path):
    """A server that speaks the part of the Ollama API that a download needs."""
    state = {"installed": [], "stream": [], "pulled": 0}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, *lines):
            self.send_response(200)
            self.end_headers()
            self.wfile.write("\n".join(map(json.dumps, lines)).encode())

        def do_GET(self):
            self.reply({"models": [{"model": m, "size": 1} for m in state["installed"]]})

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            state["pulled"] += 1
            self.reply(*state["stream"])

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(llm, "DEFAULT_MODEL_SIZE", 100)
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path))
    yield state
    server.shutdown()
    server.server_close()


def test_a_missing_model_is_downloaded_with_its_progress(ollama_server):
    ollama_server["stream"] = [
        {"status": "pulling manifest"},
        {"status": "pulling a", "digest": "a", "total": 60, "completed": 30},
        {"status": "pulling b", "digest": "b", "total": 40, "completed": 40},
        {"status": "pulling a", "digest": "a", "total": 60, "completed": 60},
        {"status": "success"},
    ]
    seen = []
    llm.download_default_model(seen.append)
    assert seen == [0, 30, 70, 100, 100]


def test_an_installed_model_is_not_downloaded_again(ollama_server):
    ollama_server["installed"] = [llm.DEFAULT_MODEL]
    llm.download_default_model(pytest.fail)
    assert ollama_server["pulled"] == 0


def test_a_failed_download_can_be_continued(ollama_server):
    ollama_server["stream"] = [{"error": "no network"}]
    with pytest.raises(AppError, match="no network.*again to continue"):
        llm.download_default_model(lambda _: None)


def test_a_full_disk_stops_before_the_download(ollama_server, monkeypatch):
    monkeypatch.setattr(llm, "DEFAULT_MODEL_SIZE", 10**18)
    with pytest.raises(AppError, match="GB of disk"):
        llm.download_default_model(pytest.fail)

    assert ollama_server["pulled"] == 0

import pytest
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel

from yt_to_article import agents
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

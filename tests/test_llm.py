import sys
from types import ModuleType

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from scout import llm


class ExampleOutput(BaseModel):
    value: str


def test_nemotron_35_disables_thinking_for_structured_output(monkeypatch):
    calls = {}

    class FakeChatNVIDIA:
        def __init__(self, **kwargs):
            calls.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "langchain_nvidia_ai_endpoints",
        ModuleType("langchain_nvidia_ai_endpoints"),
    )
    sys.modules["langchain_nvidia_ai_endpoints"].ChatNVIDIA = FakeChatNVIDIA
    llm.get_llm.cache_clear()
    try:
        llm.get_llm("nvidia/nemotron-3.5-lightning-30b-a3b")
    finally:
        llm.get_llm.cache_clear()

    assert calls["model_kwargs"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_structured_call_uses_native_pydantic_output(monkeypatch):
    class StructuredRunnable:
        def invoke(self, messages):
            return {"value": "native"}

    class FakeModel:
        def with_structured_output(self, schema):
            assert schema is ExampleOutput
            return StructuredRunnable()

    monkeypatch.setattr(llm, "_model_names", lambda: ["primary"])
    monkeypatch.setattr(llm, "get_llm", lambda *args: FakeModel())

    assert llm.structured_call(ExampleOutput, [HumanMessage(content="return data")]) == ExampleOutput(value="native")


def test_missing_tool_call_is_not_retried_before_json_fallback(monkeypatch):
    calls = {"tool": 0}

    class ToolRunnable:
        def invoke(self, messages):
            calls["tool"] += 1
            return AIMessage(content="I could not produce the requested output.")

    class JsonRunnable:
        def invoke(self, messages):
            return AIMessage(content='{"value":"json fallback"}')

    class FakeModel:
        def with_structured_output(self, schema):
            return type("EmptyRunnable", (), {"invoke": lambda self, messages: None})()

        def bind_tools(self, *args, **kwargs):
            return ToolRunnable()

        def bind(self, **kwargs):
            return JsonRunnable()

    monkeypatch.setattr(llm, "_model_names", lambda: ["primary"])
    monkeypatch.setattr(llm, "get_llm", lambda *args: FakeModel())

    result = llm.structured_call(ExampleOutput, [HumanMessage(content="return data")])

    assert result == ExampleOutput(value="json fallback")
    assert calls["tool"] == 1

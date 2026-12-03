"""
tests/test_llm_client.py  -  run with:  python -m pytest tests/test_llm_client.py -v

Offline: a fake provider client is plugged in, so no API calls are made and your .env is not used.
"""
from types import SimpleNamespace as NS

import src.ai.llm_client as llm_module
from src.ai.llm_client import MAX_TOKENS_CEILING, LLMClient, LLMError, strip_thinking


class FakeErr(Exception):
    def __init__(self, status):
        self.status_code = status


class FakeCompletions:
    """Plays back scripted outcomes: a string = answer, ('empty', finish_reason), or an exception."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        if isinstance(out, tuple):
            return NS(choices=[NS(message=NS(content=None, reasoning_content="long thoughts"), finish_reason=out[1])])
        return NS(choices=[NS(message=NS(content=out, reasoning_content="ignored"), finish_reason="stop")])


def make_client(*outcomes, provider="nvidia", thinking="default"):
    c = LLMClient()
    comp = FakeCompletions(*outcomes)
    c._client = NS(chat=NS(completions=comp))
    c.provider, c.model = provider, "test-model"
    c._settings = NS(llm_thinking=thinking)
    return c, comp


def ask(c, **kw):
    return c.generate("system", [{"role": "user", "content": "hi"}], **kw)


def test_normal_answer_ignores_reasoning_and_passes_parameters():
    c, comp = make_client("SELECT 1")
    assert ask(c, temperature=0.0, max_tokens=500) == "SELECT 1"
    call = comp.calls[0]
    assert call["model"] == "test-model" and call["max_tokens"] == 500 and call["temperature"] == 0.0
    assert call["messages"][0] == {"role": "system", "content": "system"} and "extra_body" not in call


def test_thinking_switch_is_sent_only_to_nvidia_when_asked():
    for setting, expected in [("off", False), ("on", True)]:
        c, comp = make_client("ok", thinking=setting)
        ask(c)
        assert comp.calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": expected}}
    c, comp = make_client("ok", thinking="default")
    ask(c)
    assert "extra_body" not in comp.calls[0]
    c, comp = make_client("ok", provider="openai", thinking="off")
    ask(c)
    assert "extra_body" not in comp.calls[0]                      # other providers never get NVIDIA's switch


def test_empty_answer_after_running_out_of_tokens_is_retried_with_more_tokens():
    c, comp = make_client(("empty", "length"), ("empty", "length"), "the real answer")
    assert ask(c, max_tokens=1000) == "the real answer"
    assert [k["max_tokens"] for k in comp.calls] == [1000, 2000, 4000]


def test_empty_answer_for_other_reasons_is_retried_with_the_same_budget():
    c, comp = make_client(("empty", "stop"), "fine")
    assert ask(c, max_tokens=1000) == "fine" and [k["max_tokens"] for k in comp.calls] == [1000, 1000]


def test_persistent_empty_answers_give_a_helpful_error_and_respect_the_ceiling():
    c, comp = make_client(*[("empty", "length")] * 4)
    try:
        ask(c, max_tokens=10000)
    except LLMError as exc:
        assert "LLM_THINKING=off" in str(exc)
    else:
        raise AssertionError("expected LLMError")
    assert len(comp.calls) == 4 and max(k["max_tokens"] for k in comp.calls) == MAX_TOKENS_CEILING


def test_rate_limits_are_retried_with_backoff_but_bad_keys_are_not():
    slept = []
    original = llm_module.time.sleep
    llm_module.time.sleep = lambda s: slept.append(s)
    try:
        c, comp = make_client(FakeErr(429), FakeErr(503), "ok")
        assert ask(c) == "ok" and slept == [2, 4]
        slept.clear()
        c, comp = make_client(FakeErr(401))
        try:
            ask(c)
        except LLMError as exc:
            assert "API key" in str(exc) and slept == [] and len(comp.calls) == 1
        else:
            raise AssertionError("expected LLMError")
        for status, word in [(404, "LLM_MODEL"), (410, "retired")]:
            c, _ = make_client(FakeErr(status))
            try:
                ask(c)
            except LLMError as exc:
                assert word in str(exc)
    finally:
        llm_module.time.sleep = original


def test_inline_thinking_tags_are_removed_and_empty_after_stripping_is_an_error():
    assert strip_thinking("<think>hmm</think>SELECT 1") == "SELECT 1"
    c, _ = make_client("<think>only thoughts</think>")
    try:
        ask(c)
    except LLMError:
        return
    raise AssertionError("expected LLMError")
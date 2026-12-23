"""LLM client behaviour on free-tier errors, and batched judging. No network."""
import pytest

from app.llm import DailyLimitReached, LLMClient, is_daily_limit, parse_wait
from evaluation.judge import judge_batch

TPM = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` in organization org_x "
       "service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 6100, Requested 3200. "
       "Please try again in 9.75s.")
RPD = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on requests per day (RPD): "
       "Limit 100, Used 100, Requested 1. Please try again in 1h12m3.5s.")


def test_parse_wait_and_daily():
    assert parse_wait(TPM) == pytest.approx(9.75)
    assert parse_wait(RPD) == pytest.approx(3600 + 12 * 60 + 3.5)
    assert not is_daily_limit(TPM) and is_daily_limit(RPD)


class _Resp:
    def __init__(self, c):
        self.content = c


class _FakeChat:
    def __init__(self, script):
        self.script = list(script)

    def invoke(self, _):
        x = self.script.pop(0)
        if isinstance(x, Exception):
            raise x
        return _Resp(x)


def _client(tmp_path, script, model="m1,m2"):
    c = LLMClient(provider="groq", model=model, rpm=10_000, cache_path=tmp_path / "c.sqlite")
    fake = _FakeChat(script)
    type(c).llm = property(lambda self: fake)  # no network
    return c


def test_waits_on_per_minute_limit_then_succeeds(tmp_path, monkeypatch):
    slept = []
    monkeypatch.setattr("app.llm.time.sleep", lambda s: slept.append(s))
    c = _client(tmp_path, [RuntimeError(TPM), "<think>x</think>ঠিক"])
    assert c.complete("s", "u") == "ঠিক"
    assert any(s == pytest.approx(10.75) for s in slept)


def test_daily_limit_stops_with_clear_error(tmp_path):
    c = _client(tmp_path, [RuntimeError(RPD)])
    with pytest.raises(DailyLimitReached, match="72 minutes"):
        c.complete("s", "u")


def test_falls_back_to_next_model(tmp_path):
    c = _client(tmp_path, [RuntimeError("Error code: 404 - model_not_found: The model `m1` does not exist"), "ok"])
    assert c.complete("s", "u") == "ok" and c.model == "m2"


class _Judge:
    def __init__(self, replies):
        self.replies = list(replies)

    def complete(self, system, user):
        return self.replies.pop(0)


def test_judge_batch_parses_array_and_regrades_missing():
    items = [{"id": "q1", "question": "?", "gold": "১০ দিন", "pred": "১০ দিন"},
             {"id": "q2", "question": "?", "gold": "৮ ঘণ্টা", "pred": "৬ ঘণ্টা"}]
    j = _Judge(['```json\n[{"id": "q1", "verdict": "correct", "reason": "ok"}]\n```',
                '{"verdict": "incorrect", "reason": "wrong number"}'])
    out = judge_batch(j, items)
    assert out["q1"]["score"] == 1.0 and out["q2"]["score"] == 0.0

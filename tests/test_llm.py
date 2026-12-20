from tgrag.llm.clients import AnthropicClient, OfflineClient, make_llm
from tgrag.llm.prompts import build_user_prompt


def test_prompt_contains_ids_and_evidence_marker():
    p = build_user_prompt("q?", ["a --uses--> b"], ["passage"], ["extra"])
    assert "[F1] a --uses--> b" in p and "[P1] passage" in p and "### EVIDENCE" in p


def test_factory_falls_back_offline_without_key():
    assert isinstance(make_llm("auto", None, "m"), OfflineClient)
    assert isinstance(make_llm("auto", "k", "m"), AnthropicClient)


def test_anthropic_client_request_shape(monkeypatch):
    captured = {}

    class R:
        def raise_for_status(self): pass
        def json(self): return {"content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]}

    def fake_post(url, **kw):
        captured.update(url=url, **kw)
        return R()
    monkeypatch.setattr("tgrag.llm.clients.requests.post", fake_post)
    out = AnthropicClient("KEY", "model-x").complete("sys", "user", 50)
    assert out == "hi there" and captured["json"]["model"] == "model-x" and captured["headers"]["x-api-key"] == "KEY"

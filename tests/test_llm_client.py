"""LLMClient HTTP behaviour. URLs come from conftest: MODEL_URL=localhost:9999."""

import json

import httpx
import pytest
import respx

from app.client import LLMClient


@respx.mock
def test_generate_returns_model_output():
    respx.post("http://localhost:9999/ollama/api/generate").mock(
        return_value=httpx.Response(200, json={"response": "hello"})
    )
    assert LLMClient().generate([{"role": "user", "content": "hi"}]) == "hello"


@respx.mock
def test_generate_raises_on_http_error():
    """A 500 must surface, not masquerade as an empty model answer."""
    respx.post("http://localhost:9999/ollama/api/generate").mock(
        return_value=httpx.Response(500, json={"error": "boom"})
    )
    with pytest.raises(httpx.HTTPStatusError):
        LLMClient().generate([{"role": "user", "content": "hi"}])


@respx.mock
def test_rerank_sorts_by_score_and_respects_top_n():
    respx.post("http://localhost:9999/ollama/api/rerank").mock(
        return_value=httpx.Response(200, json={"results": [
            {"index": 2, "score": 0.9},
            {"index": 0, "score": 0.1},
            {"index": 1, "score": 0.5},
        ]})
    )
    out = LLMClient().rerank("P/E", ["a", "b", "c"], top_n=2)
    assert [r["index"] for r in out] == [2, 1]


@respx.mock
def test_rerank_sends_model_and_documents():
    route = respx.post("http://localhost:9999/ollama/api/rerank").mock(
        return_value=httpx.Response(200, json={"results": [{"index": 0, "score": 0.7}]})
    )
    LLMClient().rerank("P/E", ["doc1", "doc2"])
    body = route.calls[0].request.content.decode()
    assert "test-rerank" in body
    assert "doc1" in body


@respx.mock
def test_rerank_with_no_documents_makes_no_request():
    """Empty input short-circuits; an unmocked request would raise here."""
    assert LLMClient().rerank("P/E", []) == []


@respx.mock
def test_chat_uses_ollama_chat_endpoint():
    respx.post("http://localhost:9999/ollama/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": "hi there"}})
    )
    assert LLMClient().chat([{"role": "user", "content": "hi"}]) == "hi there"


@respx.mock
def test_classify_returns_openai_envelope():
    respx.post("http://localhost:9999/ollama/api/chat").mock(
        return_value=httpx.Response(200, json={"message": {"content": '{"label": "x"}'}})
    )
    out = LLMClient().classify([{"role": "user", "content": "hi"}])
    assert out == {"choices": [{"message": {"content": '{"label": "x"}'}}]}


@respx.mock
def test_rerank_falls_back_to_embedding_similarity_on_404():
    """Servers without /ollama/api/rerank rerank by embedding cosine similarity."""
    respx.post("http://localhost:9999/ollama/api/rerank").mock(
        return_value=httpx.Response(404, json={"error": "not found"})
    )

    vecs = {
        "P/E": [1.0, 0.0, 0.0],
        "a": [1.0, 0.0, 0.0],
        "b": [0.0, 1.0, 0.0],
        "c": [0.0, 0.0, 1.0],
    }

    def _embed(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        return httpx.Response(200, json={"embeddings": [vecs[body["input"]]]})

    respx.post("http://localhost:9999/ollama/api/embed").mock(side_effect=_embed)

    out = LLMClient().rerank("P/E", ["a", "b", "c"], top_n=2)
    assert [r["index"] for r in out] == [0, 1]
    assert out[0]["score"] == 1.0

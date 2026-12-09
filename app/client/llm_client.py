from __future__ import annotations
import logging, time
import httpx
from ..config import get_settings

log = logging.getLogger(__name__)


class LLMClient:
    def __init__(self):
        self.settings = get_settings()
        base = self.settings.MODEL_URL.rstrip("/")
        self.chat_url = f"{base}/llm/v1/chat/completions"
        self.embedding_model_url = f"{base}/embed/v1/embeddings"
        self.reranker_model_url = f"{base}/rerank/v1/rerank"
        self.client = httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=300.0, write=30.0, pool=15.0))

    def _post(self, url: str, payload: dict, retries: int = 2) -> httpx.Response:
        last = None
        for attempt in range(retries + 1):
            try:
                r = self.client.post(url, json=payload)
                r.raise_for_status()
                return r
            except (httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ConnectError) as e:
                last = e
                log.warning("POST %s failed (%s) attempt %d/%d", url, e, attempt + 1, retries + 1)
                time.sleep(2 * (attempt + 1))
        raise last

    @staticmethod
    def _fold_system(messages: list[dict]) -> list[dict]:
        """Mistral templates reject a system role; merge it into the first user turn."""
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        rest = [dict(m) for m in messages if m["role"] != "system"]
        if system and rest:
            rest[0]["content"] = f"{system}\n\n{rest[0]['content']}"
        return rest or messages

    def chat(self, messages, temperature=0.1, max_tokens=512) -> str:
        r = self._post(self.chat_url, {
            "messages": self._fold_system(messages),
            "temperature": temperature, "max_tokens": max_tokens, "stream": False})
        return r.json()["choices"][0]["message"]["content"]

    def generate(self, messages, temperature=0.1, max_tokens=512) -> str:
        return self.chat(messages, temperature, max_tokens)

    def classify(self, messages) -> dict:
        content = self.chat(messages, temperature=0, max_tokens=200)
        return {"choices": [{"message": {"content": content}}]}

    def embed(self, text: str) -> dict:
        return self._post(self.embedding_model_url, {"input": text}).json()

    def rerank(self, query: str, documents: list[str], top_n: int | None = None) -> list[dict]:
        if not documents:
            return []
        payload = {"query": query, "documents": documents}
        if top_n is not None:
            payload["top_n"] = top_n
        data = self._post(self.reranker_model_url, payload).json()
        results = [{"index": r["index"], "score": r.get("relevance_score", r.get("score", 0.0))}
                   for r in data.get("results", [])]
        results.sort(key=lambda r: r["score"], reverse=True)
        return results[:top_n] if top_n is not None else results

    def _embed_vec(self, text: str) -> list[float]:
        resp = self.client.post(
            self.embedding_model_url,
            json={"model": self.settings.EMBEDDING_MODEL, "input": text},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if data.get("embeddings"):
            return data["embeddings"][0]
        if data.get("embedding") is not None:
            return data["embedding"]
        raise RuntimeError(f"unexpected embed response keys: {sorted(data)}")

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

    def _rerank_by_embedding(self, query: str, documents: list[str],
                             top_n: int | None = None) -> list[dict]:
        """Rerank by cosine similarity of BGE-M3 embeddings (rerank-free servers)."""
        q_vec = self._embed_vec(query)
        scored = [
            {"index": i, "score": self._cosine(q_vec, self._embed_vec(doc))}
            for i, doc in enumerate(documents)
        ]
        scored.sort(key=lambda r: r["score"], reverse=True)
        log.info("embedding-reranked %d documents, top score %.4f",
                 len(documents), scored[0]["score"] if scored else 0.0)
        return scored[:top_n] if top_n is not None else scored

"""Hybrid retrieval: Pinecone dense + BM25, fused with RRF, then cross-encoder rerank."""
import json
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi

from clinagent import config


@lru_cache
def _chunks():
    if not config.CHUNKS_PATH.exists():
        return []
    return [json.loads(l) for l in config.CHUNKS_PATH.read_text().splitlines() if l.strip()]


@lru_cache
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")  # CPU: required on HF ZeroGPU


@lru_cache
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, device="cpu")


@lru_cache
def _index():
    if not config.PINECONE_API_KEY:
        return None
    from pinecone import Pinecone
    return Pinecone(api_key=config.PINECONE_API_KEY).Index(config.PINECONE_INDEX)


def _dense(query, service, k) -> list[dict]:
    q = _embedder().encode(query, normalize_embeddings=True)
    if _index() is not None:
        res = _index().query(vector=q.tolist(), top_k=k, namespace=service, include_metadata=True)
        return [dict(m["metadata"], id=m["id"]) for m in res["matches"]]
    pool = [c for c in _chunks() if c["service"] == service]  # offline fallback
    if not pool:
        return []
    m = _embedder().encode([c["text"] for c in pool], normalize_embeddings=True)
    return [pool[i] for i in np.argsort(-(m @ q))[:k]]


def _bm25(query, service, k) -> list[dict]:
    """Keyword search over the local chunks file (skipped when it is absent, e.g. on HF Spaces)."""
    pool = [c for c in _chunks() if c["service"] == service]
    if not pool:
        return []
    bm = BM25Okapi([c["text"].lower().split() for c in pool])
    scores = bm.get_scores(query.lower().split())
    return [pool[i] for i in np.argsort(-scores)[:k]]


def search(queries: list[str], service: str, k: int = config.TOP_K, rerank: bool = True) -> list[dict]:
    by_id: dict[str, dict] = {}
    rrf: dict[str, float] = {}
    for q in queries:
        for ranked in (_dense(q, service, 20), _bm25(q, service, 20)):
            for r, c in enumerate(ranked):
                by_id[c["id"]] = c
                rrf[c["id"]] = rrf.get(c["id"], 0) + 1 / (60 + r)
    cands = [by_id[c] for c in sorted(rrf, key=rrf.get, reverse=True)[:20]]
    if rerank and cands:
        joined = " ".join(queries)
        scores = _reranker().predict([(joined, c["text"]) for c in cands])
        cands = [c for _, c in sorted(zip(scores, cands), key=lambda t: -t[0])]
    return cands[:k]

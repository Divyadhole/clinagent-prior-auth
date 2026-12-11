"""Retrieval quality with vs without reranking.

data/qrels.jsonl lines: {"query": "...", "service": "cpap", "relevant": ["chunk-id", ...]}
Write ~15 per service by reading data/chunks.jsonl after ingestion.
Usage: python -m eval.retrieval_eval
"""
import json

from clinagent import config
from clinagent.rag.retriever import search


def main(k=5):
    qrels = [json.loads(l) for l in (config.DATA / "qrels.jsonl").read_text().splitlines() if l.strip()]
    for rerank in (False, True):
        rec, mrr = [], []
        for q in qrels:
            got = [c["id"] for c in search([q["query"]], q["service"], k=k, rerank=rerank)]
            rel = set(q["relevant"])
            rec.append(len(rel & set(got)) / len(rel))
            mrr.append(next((1 / (i + 1) for i, g in enumerate(got) if g in rel), 0.0))
        print(f"rerank={rerank}: Recall@{k}={sum(rec)/len(rec):.3f}  MRR={sum(mrr)/len(mrr):.3f}  (n={len(qrels)})")


if __name__ == "__main__":
    main()

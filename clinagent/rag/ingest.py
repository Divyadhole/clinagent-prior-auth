"""Parse policy PDFs -> section-aware chunks -> Pinecone (dense) + local chunks.jsonl (BM25).

Usage: python -m clinagent.rag.ingest
Reads data/policies/manifest.yaml for per-file metadata.
"""
import json
import re

import pymupdf
import yaml

from clinagent import config

LIST_ITEM = re.compile(r"^\s*(?:[-•▪●]|\(?[0-9a-zA-Z]{1,3}[.)])\s+")
HEADING = re.compile(r"^(?:[A-Z][A-Z0-9 ,/&()-]{4,}|[IVX]+\.\s+.+|\d+(?:\.\d+)*\s+[A-Z].{2,80})$")
MAX_CHARS = 1200


def blocks(text: str):
    """Yield (heading, block) where consecutive list items stay together."""
    heading, buf = "", []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            if buf and not LIST_ITEM.match(buf[-1]):
                yield heading, " ".join(buf); buf = []
            continue
        if HEADING.match(s) and len(s) < 90:
            if buf:
                yield heading, " ".join(buf); buf = []
            heading = s
            continue
        buf.append(s)
    if buf:
        yield heading, " ".join(buf)


def chunk_pdf(path, meta):
    text = "\n".join(p.get_text() for p in pymupdf.open(path))
    chunks, cur, cur_head = [], "", ""
    for head, blk in blocks(text):
        if cur and (head != cur_head or len(cur) + len(blk) > MAX_CHARS):
            chunks.append((cur_head, cur)); cur = ""
        cur_head, cur = head, (cur + " " + blk).strip()
    if cur:
        chunks.append((cur_head, cur))
    return [
        {"id": f"{meta['policy_id']}-v{meta.get('version', 1)}-{i:03d}",
         "text": f"[{h}] {t}" if h else t, "section": h, **meta}
        for i, (h, t) in enumerate(chunks)
    ]


def main():
    from sentence_transformers import SentenceTransformer
    manifest = yaml.safe_load((config.POLICY_DIR / "manifest.yaml").read_text())
    all_chunks = []
    for fname, meta in manifest.items():
        path = config.POLICY_DIR / fname
        if not path.exists():
            print(f"skip (not downloaded): {fname}"); continue
        all_chunks += chunk_pdf(path, meta)
    print(f"{len(all_chunks)} chunks")
    config.CHUNKS_PATH.write_text("\n".join(json.dumps(c) for c in all_chunks))

    if not config.PINECONE_API_KEY:
        print("PINECONE_API_KEY not set: local-only index (retriever falls back to in-memory dense)."); return
    from pinecone import Pinecone, ServerlessSpec
    emb = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    if config.PINECONE_INDEX not in pc.list_indexes().names():
        pc.create_index(config.PINECONE_INDEX, dimension=emb.get_embedding_dimension(),
                        metric="cosine", spec=ServerlessSpec(cloud="aws", region="us-east-1"))
    index = pc.Index(config.PINECONE_INDEX)
    vecs = emb.encode([c["text"] for c in all_chunks], normalize_embeddings=True, batch_size=32)
    for c, v in zip(all_chunks, vecs):
        index.upsert(vectors=[{"id": c["id"], "values": v.tolist(), "metadata": c}], namespace=c["service"])
    print("upserted to Pinecone")


if __name__ == "__main__":
    main()

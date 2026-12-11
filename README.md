---
title: ClinAgent
emoji: 🩺
sdk: gradio
app_file: app.py
---
# ClinAgent: Multi-Agent Prior Authorization Assistant

A **LangGraph** multi-agent system that reviews prior authorization (PA) requests against CMS and payer coverage policies. It answers **Approve / Pend (missing info) / Refer to human** for each request, and every criterion is cited to a policy chunk. It never auto-denies.

> Synthetic data only. Decision support, not a coverage determination.

## Architecture

```
PA request ─► Planner ─► Retriever ─► Clinical Reasoner ─► Policy Reviewer ─► Judge ─► result
              (route +    (Pinecone dense    (fact extraction     (proposer:        (critic: grounding,
               queries)    + BM25, RRF,       with verbatim        per-criterion     citation, threshold
                           cross-encoder      quotes)              findings +        and decision-rule
                           rerank)                                 citations)        checks) ──┐
                                                         ▲                                      │
                                                         └────── revise (≤ MAX_JUDGE_LOOPS) ────┘
```

| Component | Implementation |
|---|---|
| Orchestration | LangGraph `StateGraph` with a conditional Judge → Reviewer loop ([clinagent/graph.py](clinagent/graph.py)) |
| Structured outputs | Pydantic schemas per agent ([clinagent/schemas.py](clinagent/schemas.py)) |
| RAG | Section-aware PDF chunking that keeps criteria lists intact, with metadata (policy, version, section) ([ingest.py](clinagent/rag/ingest.py)) |
| Retrieval | Pinecone dense (bge-small) + BM25 → reciprocal rank fusion → bge-reranker cross-encoder ([retriever.py](clinagent/rag/retriever.py)) |
| Grounding | Deterministic citation checks plus a Judge LLM audit |
| Observability | LangSmith traces tagged by `variant` and `case_id`, plus per-node latency in state |
| Evaluation | 4-way ablation, strict task success, bootstrap CIs, exact McNemar, failure taxonomy ([eval/](eval/)) |
| Demo | Gradio on Hugging Face Spaces ([app.py](app.py)) |

## Quickstart

```bash
pip install -r requirements.txt
cp .env.example .env               # add GOOGLE_API_KEY, PINECONE_API_KEY, LANGSMITH_API_KEY
# 1. download policy PDFs listed in data/policies/manifest.yaml
python -m clinagent.rag.ingest     # chunk + index
python data/gen_cases.py           # 48 synthetic cases with gold labels (already committed)
python -m eval.retrieval_eval      # Recall@5 / MRR with vs without rerank (needs data/qrels.jsonl)
python -m eval.run_eval --limit 8  # smoke run; drop --limit for the full ablation; add --repeats 3 for variance
python app.py                      # local demo
pytest -q                          # offline tests
```

## Synthetic dataset

[data/gen_cases.py](data/gen_cases.py) generates notes whose labels are **known by construction**: the status of each criterion is chosen first, then the note is rendered from templates. There are 4 services (CPAP / home oxygen / lumbar MRI / GLP-1), with a difficulty mix of clean, missing documentation, near-threshold (AHI 14, SpO2 89%, BMI 29.8), not met, and policy exceptions (e.g. cauda equina red flags, AHI 5–14 with symptoms).

The criteria in [clinagent/criteria.py](clinagent/criteria.py) are simplified encodings of each policy. Verify them against the PDFs you download.

## Evaluation

Variants: `single_no_rag`, `single_rag`, `multi_no_judge`, `full`.

- **Task success (strict):** the decision is correct, **all** criterion statuses are correct, and the citations are valid.
- Decision accuracy, criterion accuracy, groundedness, p50/p95 latency, and number of Judge loops.
- **Exact McNemar** test, comparing `full` against each baseline on paired cases, and bootstrap 95% CIs.
- **Failure taxonomy (first fault):** planner_misroute, retrieval_miss, criterion_dropped, hallucinated_evidence, extraction_miss, threshold_or_logic_error, decision_rule_error, citation_error, judge_loop_exhausted.

The results go to `reports/eval_report.md`.

## Results

_Run `python -m eval.run_eval` and paste in the table from `reports/eval_report.md`._

## Roadmap
- Policy-version trap cases (v1 and v2 of the same policy)
- Conflicting-documentation cases
- Drift dashboard (distribution of retrieval scores, decision mix over time)
- FHIR / Da Vinci PAS-style input

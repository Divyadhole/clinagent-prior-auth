"""LangGraph workflow: Planner -> Retriever -> Clinical Reasoner -> Policy Reviewer <-> Judge.

Variants (for ablation):
  single_no_rag   one LLM call, no retrieval
  single_rag      retrieval + one LLM call
  multi_no_judge  full pipeline without the Judge loop
  full            full pipeline with Judge critique loop
"""
import time
from functools import lru_cache
from typing import Any, TypedDict

from langchain.chat_models import init_chat_model
from langgraph.graph import END, START, StateGraph

from clinagent import config
from clinagent.criteria import CRITERIA
from clinagent.rag import retriever
from clinagent.schemas import Facts, Plan, Review, Verdict


class State(TypedDict, total=False):
    request: dict          # {case_id, note, order}
    plan: dict
    chunks: list[dict]
    facts: list[dict]
    review: dict
    verdict: dict
    loops: int
    timings: dict          # node -> seconds (summed over loops)


@lru_cache
def llm():
    return init_chat_model(config.LLM_MODEL, temperature=0)


def timed(name):
    def wrap(fn):
        def inner(state):
            t = time.perf_counter()
            out = fn(state)
            timings = dict(state.get("timings", {}))
            timings[name] = timings.get(name, 0) + time.perf_counter() - t
            return {**out, "timings": timings}
        return inner
    return wrap


def _checklist(service):
    return "\n".join(f"- {k}: {v}" for k, v in CRITERIA[service].items())


def _policy_ctx(chunks):
    if not chunks:
        return "(no policy text retrieved)"
    return "\n\n".join(f"<chunk id='{c['id']}' policy='{c['policy_id']}' v='{c.get('version')}'>\n{c['text']}\n</chunk>"
                       for c in chunks)


# ---------------- nodes ----------------
@timed("planner")
def planner(s: State):
    p = llm().with_structured_output(Plan).invoke(
        "You are the Planner in a prior-authorization review team. Classify the requested service "
        "and write search queries to retrieve its coverage criteria.\n\n"
        f"ORDER: {s['request']['order']}\nNOTE:\n{s['request']['note']}")
    return {"plan": p.model_dump()}


@timed("retriever")
def retrieve(s: State):
    p = s["plan"]
    queries = p["queries"] + list(CRITERIA[p["service"]].values())
    return {"chunks": retriever.search(queries, p["service"])}


@timed("clinical_reasoner")
def clinical(s: State):
    f = llm().with_structured_output(Facts).invoke(
        "You are the Clinical Reasoner. Extract every clinical fact relevant to this checklist, with a "
        "verbatim quote. Do NOT infer values that are not written.\n\n"
        f"CHECKLIST:\n{_checklist(s['plan']['service'])}\n\nNOTE:\n{s['request']['note']}")
    return {"facts": [x.model_dump() for x in f.facts]}


def _review_prompt(s: State, with_facts=True):
    fb = ""
    if s.get("verdict") and not s["verdict"]["passed"]:
        fb = "\n\nJUDGE FEEDBACK ON YOUR PREVIOUS REVIEW (fix all):\n- " + "\n- ".join(s["verdict"]["issues"])
    facts = f"\n\nEXTRACTED FACTS:\n{s['facts']}" if with_facts and s.get("facts") else ""
    service = s["plan"]["service"]
    return ("You are the Policy Reviewer. For EACH checklist criterion decide met / not_met / missing "
            "(missing = the note does not document it). Cite the policy chunk ids you relied on. "
            "Decision rule: any not_met -> refer; else any missing -> pend; else approve. "
            "You never deny; 'refer' sends the case to a human reviewer.\n\n"
            f"SERVICE: {service}\nCHECKLIST:\n{_checklist(service)}\n\n"
            f"POLICY TEXT:\n{_policy_ctx(s.get('chunks', []))}\n\nNOTE:\n{s['request']['note']}{facts}{fb}")


@timed("policy_reviewer")
def reviewer(s: State):
    r = llm().with_structured_output(Review).invoke(_review_prompt(s))
    return {"review": r.model_dump(), "loops": s.get("loops", 0) + 1}


def citation_problems(s: State) -> list[str]:
    """Deterministic grounding checks (also used by eval)."""
    ids = {c["id"] for c in s.get("chunks", [])}
    keys = set(CRITERIA[s["plan"]["service"]])
    out = []
    got = {f["criterion"] for f in s["review"]["findings"]}
    if missing := keys - got:
        out.append(f"No finding for criteria: {sorted(missing)}")
    for f in s["review"]["findings"]:
        if bad := [c for c in f["citation_ids"] if c not in ids]:
            out.append(f"{f['criterion']}: cites non-retrieved chunk ids {bad}")
        if ids and not f["citation_ids"]:
            out.append(f"{f['criterion']}: no policy citation")
        if f["status"] != "missing" and f["evidence"] and f["evidence"][:40] not in s["request"]["note"]:
            out.append(f"{f['criterion']}: evidence is not a verbatim quote from the note")
    return out


@timed("judge")
def judge(s: State):
    hard = citation_problems(s)
    v = llm().with_structured_output(Verdict).invoke(
        "You are the Judge. Audit the Policy Reviewer's output. Check that (1) each status is supported by "
        "the note evidence, (2) the cited policy chunk actually states the rule applied, (3) thresholds are "
        "compared correctly, (4) the decision follows the decision rule. Be strict but do not invent issues.\n\n"
        f"{_review_prompt(s)}\n\nREVIEWER OUTPUT:\n{s['review']}\n\nAUTOMATED CHECK ISSUES: {hard or 'none'}")
    issues = hard + v.issues
    return {"verdict": {"passed": not issues, "issues": issues}}


def route_after_judge(s: State):
    if s["verdict"]["passed"] or s.get("loops", 0) > config.MAX_JUDGE_LOOPS:
        return END
    return "policy_reviewer"


@timed("single_agent")
def single(s: State):
    s = {**s, "plan": s.get("plan") or planner(s)["plan"]}
    r = llm().with_structured_output(Review).invoke(_review_prompt(s, with_facts=False))
    return {"plan": s["plan"], "review": r.model_dump(), "loops": 1}


# ---------------- builders ----------------
def build(variant: str = "full"):
    g = StateGraph(State)
    if variant == "single_no_rag":
        g.add_node("single_agent", single)
        g.add_edge(START, "single_agent"); g.add_edge("single_agent", END)
    elif variant == "single_rag":
        g.add_node("planner", planner); g.add_node("retriever", retrieve); g.add_node("single_agent", single)
        g.add_edge(START, "planner"); g.add_edge("planner", "retriever")
        g.add_edge("retriever", "single_agent"); g.add_edge("single_agent", END)
    else:
        for name, fn in [("planner", planner), ("retriever", retrieve),
                         ("clinical_reasoner", clinical), ("policy_reviewer", reviewer)]:
            g.add_node(name, fn)
        g.add_edge(START, "planner"); g.add_edge("planner", "retriever")
        g.add_edge("retriever", "clinical_reasoner"); g.add_edge("clinical_reasoner", "policy_reviewer")
        if variant == "full":
            g.add_node("judge", judge)
            g.add_edge("policy_reviewer", "judge")
            g.add_conditional_edges("judge", route_after_judge, ["policy_reviewer", END])
        else:
            g.add_edge("policy_reviewer", END)
    return g.compile()


def run(request: dict, variant: str = "full") -> dict[str, Any]:
    t = time.perf_counter()
    out = build(variant).invoke(
        {"request": request, "loops": 0, "timings": {}},
        config={"run_name": f"clinagent-{variant}", "tags": [variant],
                "metadata": {"case_id": request.get("case_id"), "variant": variant}},
    )
    out["latency_s"] = time.perf_counter() - t
    return out
